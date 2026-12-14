"""
Симулятор кэша страниц с классическими политиками, ML-политиками и гибридами.

Политики:
  классика     LRU, MRU, LFU, FIFO, RR, TTL, ARC, 2Q, LIRS
  границы      OPT, OPT-bypass
  ML           ML, ML-bypass
  гибриды      H-LRU, H-FIFO, H-MRU, H-LFU, H-RR, H-TTL, H-ARC, H-2Q, H-LIRS

Режимы гибридов (hybrid_mode):
  hard           - классика даёт K кандидатов, ML выбирает одного из них (старое поведение)
  soft_weighted  - комбинированный скор = alpha * classical_score + (1-alpha) * ml_score
  rank_fusion    - Reciprocal Rank Fusion (RRF) по рангам классики и ML
  ensemble       - взвешенное голосование всех трёх режимов (hard + soft_weighted + rank_fusion)

Параметры:
  hint_k          число кандидатов (hard) или макс. кандидатов (soft). 0 = все страницы в кэше
  hint_period_s   период доставки подсказок T (сек)
  hint_latency_s  дополнительная задержка
  hybrid_mode     "hard" | "soft_weighted" | "rank_fusion" | "ensemble"
  hybrid_alpha    вес классики в soft_weighted (0 = только ML, 1 = только классика)
  rrf_k           константа RRF (по умолчанию 60)
  vote_w          вес голоса режима hard в ensemble (0.0–1.0). Остальные режимы получают вес (1 - vote_w) / 2 каждый.
                  Используется только при hybrid_mode = "ensemble" (или если vote_w < 1.0)
"""

from __future__ import annotations

import heapq
import math
import random
import warnings
from collections import OrderedDict
from itertools import islice
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns

# Надёжная активация inline-бэкенда в Jupyter.
# Прежний вариант matplotlib.use("module://matplotlib_inline.backend_inline")
# молча падал в except, если пакет matplotlib_inline не установлен или бэкенд
# уже занят pyplot -> plt.show() рендерил в пустоту, а display() (таблица)
# работал всегда. Поэтому графики не появлялись.
# Магия %matplotlib inline срабатывает в любом Jupyter (classic/lab/notebook)
# и устойчива к отсутствию module-backend'а.
try:
    from IPython.core.getipython import get_ipython
    _ip = get_ipython()
    if _ip is not None:
        _ip.run_line_magic("matplotlib", "inline")
except Exception:
    pass

warnings.filterwarnings("ignore")

try:
    from IPython.display import display, HTML
    _IN_JUPYTER = True
except ImportError:
    _IN_JUPYTER = False


CAP_S_DEFAULT = 3600.0
PAGE_BYTES = 4096

# КЛАССИЧЕСКИЕ ПОЛИТИКИ

class LRU:
    name = "LRU"
    def __init__(self, cap, **kw):
        self.cap, self.d = cap, OrderedDict()
    def access(self, x, i):
        d = self.d
        if x in d:
            d.move_to_end(x)
            return True
        if len(d) >= self.cap:
            d.popitem(last=False)
        d[x] = None
        return False
    def contents(self):
        return list(self.d)


class MRU:
    name = "MRU"
    def __init__(self, cap, **kw):
        self.cap, self.d = cap, OrderedDict()
    def access(self, x, i):
        d = self.d
        if x in d:
            d.move_to_end(x)
            return True
        if len(d) >= self.cap:
            d.popitem(last=True)
        d[x] = None
        return False
    def contents(self):
        return list(self.d)


class FIFO:
    name = "FIFO"
    def __init__(self, cap, **kw):
        self.cap, self.d = cap, OrderedDict()
    def access(self, x, i):
        d = self.d
        if x in d:
            return True
        if len(d) >= self.cap:
            d.popitem(last=False)
        d[x] = None
        return False
    def contents(self):
        return list(self.d)


class RR:
    name = "RR"
    def __init__(self, cap, seed=0, **kw):
        self.cap, self.pos, self.items = cap, {}, []
        self.rng = random.Random(seed)
    def access(self, x, i):
        pos, items = self.pos, self.items
        if x in pos:
            return True
        if len(items) >= self.cap:
            j = self.rng.randrange(len(items))
            v = items[j]
            last = items.pop()
            if j < len(items):
                items[j] = last
                pos[last] = j
            del pos[v]
        pos[x] = len(items)
        items.append(x)
        return False
    def contents(self):
        return list(self.items)


class LFU:
    name = "LFU"
    def __init__(self, cap, **kw):
        self.cap, self.cnt, self.last, self.heap = cap, {}, {}, []
    def access(self, x, i):
        cnt, last, heap = self.cnt, self.last, self.heap
        if x in cnt:
            cnt[x] += 1
            last[x] = i
            heapq.heappush(heap, (cnt[x], i, x))
            if len(heap) > 8 * self.cap + 1000:
                heap[:] = [(cnt[p], last[p], p) for p in cnt]
                heapq.heapify(heap)
            return True
        if len(cnt) >= self.cap:
            while True:
                n, tk, p = heapq.heappop(heap)
                if last.get(p) == tk:
                    del cnt[p], last[p]
                    break
        cnt[x], last[x] = 1, i
        heapq.heappush(heap, (1, i, x))
        return False
    def contents(self):
        return list(self.cnt)


class TTL:
    name = "TTL"
    def __init__(self, cap, ttl_s=60.0, t=None, **kw):
        self.cap, self.ttl, self.t, self.d = cap, ttl_s, t, OrderedDict()
    def access(self, x, i):
        now, d = self.t[i], self.d
        ins = d.get(x)
        if ins is not None:
            if now - ins <= self.ttl:
                return True
            del d[x]
        while d:
            k = next(iter(d))
            if now - d[k] > self.ttl:
                d.popitem(last=False)
            else:
                break
        if len(d) >= self.cap:
            d.popitem(last=False)
        d[x] = now
        return False
    def contents(self):
        return list(self.d)


class ARC:
    name = "ARC"
    def __init__(self, cap, **kw):
        self.c, self.p = cap, 0.0
        self.t1, self.t2, self.b1, self.b2 = OrderedDict(), OrderedDict(), OrderedDict(), OrderedDict()
    def _replace(self, x_in_b2):
        t1, t2 = self.t1, self.t2
        use_t1 = bool(t1) and ((x_in_b2 and len(t1) == int(self.p)) or len(t1) > self.p)
        if not t2:
            use_t1 = True
        if use_t1:
            k, _ = t1.popitem(last=False)
            self.b1[k] = None
        else:
            k, _ = t2.popitem(last=False)
            self.b2[k] = None
    def access(self, x, i):
        t1, t2, b1, b2, c = self.t1, self.t2, self.b1, self.b2, self.c
        if x in t1:
            del t1[x]
            t2[x] = None
            return True
        if x in t2:
            t2.move_to_end(x)
            return True
        if x in b1:
            self.p = min(float(c), self.p + max(len(b2) / max(len(b1), 1), 1.0))
            if len(t1) + len(t2) >= c:
                self._replace(False)
            del b1[x]
            t2[x] = None
            return False
        if x in b2:
            self.p = max(0.0, self.p - max(len(b1) / max(len(b2), 1), 1.0))
            if len(t1) + len(t2) >= c:
                self._replace(True)
            del b2[x]
            t2[x] = None
            return False
        l1 = len(t1) + len(b1)
        if l1 == c:
            if len(t1) < c:
                b1.popitem(last=False)
                if len(t1) + len(t2) >= c:
                    self._replace(False)
            else:
                t1.popitem(last=False)
        else:
            total = l1 + len(t2) + len(b2)
            if total >= c:
                if total == 2 * c and b2:
                    b2.popitem(last=False)
                if len(t1) + len(t2) >= c:
                    self._replace(False)
        t1[x] = None
        return False
    def contents(self):
        return list(self.t1) + list(self.t2)


class TwoQ:
    name = "2Q"
    def __init__(self, cap, **kw):
        self.c = cap
        self.kin, self.kout = max(1, cap // 4), max(1, cap // 2)
        self.a1in, self.a1out, self.am = OrderedDict(), OrderedDict(), OrderedDict()
    def _reclaim(self):
        if len(self.a1in) + len(self.am) < self.c:
            return
        if len(self.a1in) > self.kin or not self.am:
            k, _ = self.a1in.popitem(last=False)
            self.a1out[k] = None
            if len(self.a1out) > self.kout:
                self.a1out.popitem(last=False)
        else:
            self.am.popitem(last=False)
    def access(self, x, i):
        if x in self.am:
            self.am.move_to_end(x)
            return True
        if x in self.a1in:
            return True
        if x in self.a1out:
            del self.a1out[x]
            self._reclaim()
            self.am[x] = None
            return False
        self._reclaim()
        self.a1in[x] = None
        return False
    def contents(self):
        return list(self.a1in) + list(self.am)


class LIRS:
    name = "LIRS"
    def __init__(self, cap, hir_frac=0.01, **kw):
        self.c = max(2, cap)
        self.lhirs = max(1, int(self.c * hir_frac))
        self.llirs = self.c - self.lhirs
        self.S, self.Q, self.NR = OrderedDict(), OrderedDict(), OrderedDict()
        self.lir = 0
    def _prune(self):
        S = self.S
        while S:
            k = next(iter(S))
            st = S[k]
            if st == "L":
                break
            S.popitem(last=False)
            if st == "N":
                self.NR.pop(k, None)
    def _demote_bottom(self):
        self._prune()
        S = self.S
        if not S:
            return False
        k = next(iter(S))
        if S[k] != "L":
            return False
        del S[k]
        self.lir -= 1
        self.Q[k] = None
        self._prune()
        return True
    def _rebalance(self):
        while self.lir > self.llirs:
            if not self._demote_bottom():
                break
    def access(self, x, i):
        S, Q = self.S, self.Q
        st = S.get(x)
        if st == "L":
            was_bottom = next(iter(S)) == x
            S.move_to_end(x)
            if was_bottom:
                self._prune()
            return True
        if x in Q:
            if st == "H":
                S[x] = "L"
                S.move_to_end(x)
                del Q[x]
                self.lir += 1
                self._rebalance()
            else:
                S[x] = "H"
                S.move_to_end(x)
                Q.move_to_end(x)
            return True
        if self.lir + len(Q) >= self.c:
            v, _ = Q.popitem(last=False)
            if S.get(v) == "H":
                S[v] = "N"
                self.NR[v] = None
                if len(self.NR) > self.c:
                    old, _ = self.NR.popitem(last=False)
                    S.pop(old, None)
        st = S.get(x)
        if st == "N":
            del self.NR[x]
            S[x] = "L"
            S.move_to_end(x)
            self.lir += 1
            self._rebalance()
        elif self.lir < self.llirs:
            S[x] = "L"
            S.move_to_end(x)
            self.lir += 1
        else:
            S[x] = "H"
            S.move_to_end(x)
            Q[x] = None
        return False
    def contents(self):
        return [k for k, v in self.S.items() if v == "L"] + list(self.Q)


class Priority:
    def __init__(self, cap, keys, bypass=False, name="PRIO"):
        self.cap, self.keys, self.bypass, self.name = cap, keys, bypass, name
        self.cur, self.km, self.heap = {}, {}, []
    def access(self, x, i):
        k = self.keys[i]
        cur, heap = self.cur, self.heap
        if x in cur:
            cur[x] = i
            self.km[x] = k
            heapq.heappush(heap, (-k, i, x))
            if len(heap) > 8 * self.cap + 1000:
                heap[:] = [(-self.km[p], cur[p], p) for p in cur]
                heapq.heapify(heap)
            return True
        if len(cur) >= self.cap:
            while heap and cur.get(heap[0][2]) != heap[0][1]:
                heapq.heappop(heap)
            if self.bypass and -heap[0][0] <= k:
                return False
            _, _, v = heapq.heappop(heap)
            del cur[v], self.km[v]
        cur[x] = i
        self.km[x] = k
        heapq.heappush(heap, (-k, i, x))
        return False
    def contents(self):
        return list(self.cur)


# ГИБРИДЫ: КЛАССИКА + СОВЕТ ML (hard / soft_weighted / rank_fusion / ensemble)

class HintBook:
    def __init__(self, t, pred, period_s, latency_s, unknown_s):
        self.t, self.pred = t, pred
        self.T, self.lat, self.unk = float(period_s), float(latency_s), float(unknown_s)
        self.cur, self.pend = {}, {}

    def update(self, x, i):
        ti = self.t[i]
        base = ti if self.T <= 0 else (math.floor(ti / self.T) + 1) * self.T
        self.cur.pop(x, None)
        self.pend[x] = (ti + self.pred[i], base + self.lat)

    def est(self, x, now):
        p = self.pend.get(x)
        if p is not None and p[1] <= now:
            self.cur[x] = p[0]
            del self.pend[x]
        h = self.cur.get(x)
        if h is None:
            return now + self.unk
        return h if h >= now else now + (now - h)

    def forget(self, x):
        self.cur.pop(x, None)
        self.pend.pop(x, None)


class HintMixin:
    def _init_hint(self, g, args):
        if "pred_sec" not in g:
            raise ValueError("гибридам нужны предсказания ML (режим 1, pred_log.npy)")
        if "pred_l" not in g:
            g["pred_l"] = g["pred_sec"].tolist()
            g["pred_med"] = float(np.median(g["pred_sec"]))
        self.k = int(getattr(args, "hint_k", 8))          # 0 = все страницы
        self.mode = getattr(args, "hybrid_mode", "hard")
        self.alpha = float(getattr(args, "hybrid_alpha", 0.5))
        self.rrf_k = int(getattr(args, "rrf_k", 60))
        self.vote_w = float(getattr(args, "vote_w", 1.0))
        self.t_l = g["t_l"]
        self.book = HintBook(
            g["t_l"], g["pred_l"],
            getattr(args, "hint_period_s", 5.0),
            getattr(args, "hint_latency_s", 0.0),
            g.get("pred_med", 0.0)
        )
        self._i = 0

    def _ml_score(self, x, i):
        # Чем больше - тем лучше жертва
        return self.book.est(x, self.t_l[i])

    # Выбор политики

    def _choose(self, cands, i, classical_scores=None):

        # Выбор кандидата на вытеснение.
        # Поддерживает новый режим "ensemble" с весами vote_w

        if not cands:
            return None

        mode = getattr(self, 'mode', 'hard')
        vote_w = getattr(self, 'vote_w', None)

        # Активируем ансамбль, если режим "ensemble" или явно задан vote_w < 1.0
        if mode == "ensemble" or (vote_w is not None and vote_w < 1.0):
            if vote_w is None:
                vote_w = 1.0

            ml_raw = [self._ml_score(x, i) for x in cands]
            cl_raw = [classical_scores.get(x, 0.0) for x in cands]

            def norm(vals):
                mn, mx = min(vals), max(vals)
                if mx - mn < 1e-12:
                    return [0.5] * len(vals)
                return [(v - mn) / (mx - mn) for v in vals]

            ml_n = norm(ml_raw)
            cl_n = norm(cl_raw)

            # Вычисляем ранги для RRF (0 = лучший)
            cl_sorted = sorted(cands, key=lambda x: classical_scores.get(x, 0.0), reverse=True)
            ml_sorted = sorted(cands, key=lambda x: self._ml_score(x, i), reverse=True)
            cl_rank = {x: r for r, x in enumerate(cl_sorted)}
            ml_rank = {x: r for r, x in enumerate(ml_sorted)}

            rrf_raw = [1.0 / (self.rrf_k + cl_rank[x]) + 1.0 / (self.rrf_k + ml_rank[x]) for x in cands]
            rrf_n = norm(rrf_raw)

            alpha = getattr(self, 'alpha', 0.5)
            w_soft = (1.0 - vote_w) / 2.0
            w_rrf = (1.0 - vote_w) / 2.0

            best, best_s = cands[0], -math.inf
            for j, x in enumerate(cands):
                # В hard режиме решение принимает только ML, поэтому его скор = нормализованный ML скор
                s_hard = ml_n[j]
                # Soft режим
                s_soft = alpha * cl_n[j] + (1.0 - alpha) * ml_n[j]
                # RRF режим (уже нормализован)
                s_rrf = rrf_n[j]

                # Итоговый взвешенный скор
                s_final = vote_w * s_hard + w_soft * s_soft + w_rrf * s_rrf

                if s_final > best_s:
                    best, best_s = x, s_final
            return best

        # Старая логика для чистых режимов
        if mode == "hard" or classical_scores is None:
            best, be = cands[0], -math.inf
            for x in cands:
                e = self._ml_score(x, i)
                if e > be:
                    best, be = x, e
            return best

        if mode == "soft_weighted":
            ml_raw = [self._ml_score(x, i) for x in cands]
            cl_raw = [classical_scores.get(x, 0.0) for x in cands]

            def norm(vals):
                mn, mx = min(vals), max(vals)
                if mx - mn < 1e-12: return [0.5] * len(vals)
                return [(v - mn) / (mx - mn) for v in vals]

            ml_n = norm(ml_raw)
            cl_n = norm(cl_raw)
            best, best_s = cands[0], -math.inf
            for x, c, m in zip(cands, cl_n, ml_n):
                s = self.alpha * c + (1.0 - self.alpha) * m
                if s > best_s:
                    best, best_s = x, s
            return best

        if mode == "rank_fusion":
            cl_rank = {x: r for r, x in enumerate(cands)}
            ml_sorted = sorted(cands, key=lambda x: self._ml_score(x, i), reverse=True)
            ml_rank = {x: r for r, x in enumerate(ml_sorted)}
            best, best_s = cands[0], -math.inf
            for x in cands:
                s = (1.0 / (self.rrf_k + cl_rank[x]) + 1.0 / (self.rrf_k + ml_rank[x]))
                if s > best_s:
                    best, best_s = x, s
            return best

        return cands[0]

    def _limit_cands(self, ordered):
        # ordered - список в порядке предпочтения классики (лучший кандидат первый)
        if self.k <= 0 or self.k >= len(ordered):
            return list(ordered)
        return list(islice(ordered, self.k))

    def access(self, x, i):
        self._i = i
        hit = self._access(x, i)
        self.book.update(x, i)
        return hit

    def _access(self, x, i):
        return super(HintMixin, self).access(x, i)


# -------------------- Конкретные гибриды --------------------

class HLRU(HintMixin, LRU):
    name = "H-LRU"
    def __init__(self, cap, g, args):
        LRU.__init__(self, cap)
        self._init_hint(g, args)
    def _access(self, x, i):
        d = self.d
        if x in d:
            d.move_to_end(x)
            return True
        if len(d) >= self.cap:
            ordered = list(d)                          # LRU: самый старый первый
            cands = self._limit_cands(ordered)
            cl_scores = {p: float(len(cands) - r) for r, p in enumerate(cands)}
            v = self._choose(cands, i, classical_scores=cl_scores)
            del d[v]
            self.book.forget(v)
        d[x] = None
        return False


class HFIFO(HintMixin, FIFO):
    name = "H-FIFO"
    def __init__(self, cap, g, args):
        FIFO.__init__(self, cap)
        self._init_hint(g, args)
    def _access(self, x, i):
        d = self.d
        if x in d:
            return True
        if len(d) >= self.cap:
            ordered = list(d)
            cands = self._limit_cands(ordered)
            cl_scores = {p: float(len(cands) - r) for r, p in enumerate(cands)}
            v = self._choose(cands, i, classical_scores=cl_scores)
            del d[v]
            self.book.forget(v)
        d[x] = None
        return False


class HMRU(HintMixin, MRU):
    name = "H-MRU"
    def __init__(self, cap, g, args):
        MRU.__init__(self, cap)
        self._init_hint(g, args)
    def _access(self, x, i):
        d = self.d
        if x in d:
            d.move_to_end(x)
            return True
        if len(d) >= self.cap:
            ordered = list(reversed(d))                # MRU: самый свежий первый
            cands = self._limit_cands(ordered)
            cl_scores = {p: float(len(cands) - r) for r, p in enumerate(cands)}
            v = self._choose(cands, i, classical_scores=cl_scores)
            del d[v]
            self.book.forget(v)
        d[x] = None
        return False


class HRR(HintMixin, RR):
    name = "H-RR"
    def __init__(self, cap, g, args):
        RR.__init__(self, cap, seed=args.seed)
        self._init_hint(g, args)
    def _access(self, x, i):
        pos, items = self.pos, self.items
        if x in pos:
            return True
        if len(items) >= self.cap:
            n = len(items)
            k = n if self.k <= 0 else min(self.k, n)
            idx, seen = [], set()
            while len(idx) < k:
                j = self.rng.randrange(n)
                if j not in seen:
                    seen.add(j)
                    idx.append(j)
            cands = [items[j] for j in idx]
            # у RR нет сильного сигнала → все classical_scores одинаковые
            cl_scores = {p: 1.0 for p in cands}
            v = self._choose(cands, i, classical_scores=cl_scores)
            j = pos[v]
            last = items.pop()
            if j < len(items):
                items[j] = last
                pos[last] = j
            del pos[v]
            self.book.forget(v)
        pos[x] = len(items)
        items.append(x)
        return False


class HLFU(HintMixin, LFU):
    name = "H-LFU"
    def __init__(self, cap, g, args):
        LFU.__init__(self, cap)
        self._init_hint(g, args)
    def _access(self, x, i):
        cnt, last, heap = self.cnt, self.last, self.heap
        if x in cnt:
            cnt[x] += 1
            last[x] = i
            heapq.heappush(heap, (cnt[x], i, x))
            if len(heap) > 8 * self.cap + 1000:
                heap[:] = [(cnt[p], last[p], p) for p in cnt]
                heapq.heapify(heap)
            return True
        if len(cnt) >= self.cap:
            # собираем кандидатов из кучи (самые редкие)
            cands_entries = []
            seen = set()
            tmp = []
            while heap and len(cands_entries) < (self.k if self.k > 0 else len(cnt)):
                e = heapq.heappop(heap)
                tmp.append(e)
                p = e[2]
                if last.get(p) == e[1] and p not in seen:
                    cands_entries.append(e)
                    seen.add(p)
            # возвращаем неиспользованные
            for e in tmp:
                if e[2] not in seen or e not in cands_entries:
                    heapq.heappush(heap, e)
            cands = [e[2] for e in cands_entries]
            # classical_score: чем меньше частота — тем лучше жертва
            cl_scores = {e[2]: -float(e[0]) for e in cands_entries}
            v = self._choose(cands, i, classical_scores=cl_scores)
            for e in cands_entries:
                if e[2] != v:
                    heapq.heappush(heap, e)
            del cnt[v], last[v]
            self.book.forget(v)
        cnt[x], last[x] = 1, i
        heapq.heappush(heap, (1, i, x))
        return False


class HTTL(HintMixin, TTL):
    name = "H-TTL"
    def __init__(self, cap, g, args):
        TTL.__init__(self, cap, ttl_s=args.ttl_s, t=g["t_l"])
        self._init_hint(g, args)
    def _access(self, x, i):
        now, d = self.t[i], self.d
        ins = d.get(x)
        if ins is not None:
            if now - ins <= self.ttl:
                return True
            del d[x]
            self.book.forget(x)
        while d:
            k0 = next(iter(d))
            if now - d[k0] > self.ttl:
                d.popitem(last=False)
                self.book.forget(k0)
            else:
                break
        if len(d) >= self.cap:
            ordered = list(d)
            cands = self._limit_cands(ordered)
            cl_scores = {p: float(len(cands) - r) for r, p in enumerate(cands)}
            v = self._choose(cands, i, classical_scores=cl_scores)
            del d[v]
            self.book.forget(v)
        d[x] = now
        return False


class HARC(HintMixin, ARC):
    name = "H-ARC"
    def __init__(self, cap, g, args):
        ARC.__init__(self, cap)
        self._init_hint(g, args)
    def _replace(self, x_in_b2):
        t1, t2 = self.t1, self.t2
        use_t1 = bool(t1) and ((x_in_b2 and len(t1) == int(self.p)) or len(t1) > self.p)
        if not t2:
            use_t1 = True
        src, ghost = (t1, self.b1) if use_t1 else (t2, self.b2)
        ordered = list(src)
        cands = self._limit_cands(ordered)
        cl_scores = {p: float(len(cands) - r) for r, p in enumerate(cands)}
        v = self._choose(cands, self._i, classical_scores=cl_scores)
        del src[v]
        ghost[v] = None
        self.book.forget(v)
    def _access(self, x, i):
        t1, t2, b1, b2, c = self.t1, self.t2, self.b1, self.b2, self.c
        if x in t1:
            del t1[x]
            t2[x] = None
            return True
        if x in t2:
            t2.move_to_end(x)
            return True
        if x in b1:
            self.p = min(float(c), self.p + max(len(b2) / max(len(b1), 1), 1.0))
            if len(t1) + len(t2) >= c:
                self._replace(False)
            del b1[x]
            t2[x] = None
            return False
        if x in b2:
            self.p = max(0.0, self.p - max(len(b1) / max(len(b2), 1), 1.0))
            if len(t1) + len(t2) >= c:
                self._replace(True)
            del b2[x]
            t2[x] = None
            return False
        l1 = len(t1) + len(b1)
        if l1 == c:
            if len(t1) < c:
                b1.popitem(last=False)
                if len(t1) + len(t2) >= c:
                    self._replace(False)
            else:
                ordered = list(t1)
                cands = self._limit_cands(ordered)
                cl_scores = {p: float(len(cands) - r) for r, p in enumerate(cands)}
                v = self._choose(cands, i, classical_scores=cl_scores)
                del t1[v]
                self.book.forget(v)
        else:
            total = l1 + len(t2) + len(b2)
            if total >= c:
                if total == 2 * c and b2:
                    b2.popitem(last=False)
                if len(t1) + len(t2) >= c:
                    self._replace(False)
        t1[x] = None
        return False


class H2Q(HintMixin, TwoQ):
    name = "H-2Q"
    def __init__(self, cap, g, args):
        TwoQ.__init__(self, cap)
        self._init_hint(g, args)
        self.scope = getattr(args, "hint_2q_scope", "am")
    def _reclaim(self):
        if len(self.a1in) + len(self.am) < self.c:
            return
        if len(self.a1in) > self.kin or not self.am:
            ordered = list(self.a1in)
            kk = self.k if self.scope in ("both", "a1in") else 1
            if kk <= 0:
                kk = len(ordered)
            cands = list(islice(ordered, kk))
            cl_scores = {p: float(len(cands) - r) for r, p in enumerate(cands)}
            v = self._choose(cands, self._i, classical_scores=cl_scores)
            del self.a1in[v]
            self.a1out[v] = None
            if len(self.a1out) > self.kout:
                self.a1out.popitem(last=False)
        else:
            ordered = list(self.am)
            kk = self.k if self.scope in ("both", "am") else 1
            if kk <= 0:
                kk = len(ordered)
            cands = list(islice(ordered, kk))
            cl_scores = {p: float(len(cands) - r) for r, p in enumerate(cands)}
            v = self._choose(cands, self._i, classical_scores=cl_scores)
            del self.am[v]
        self.book.forget(v)


class HLIRS(HintMixin, LIRS):
    name = "H-LIRS"
    def __init__(self, cap, g, args):
        LIRS.__init__(self, cap)
        self._init_hint(g, args)
    def _access(self, x, i):
        S, Q = self.S, self.Q
        st = S.get(x)
        if st == "L":
            was_bottom = next(iter(S)) == x
            S.move_to_end(x)
            if was_bottom:
                self._prune()
            return True
        if x in Q:
            if st == "H":
                S[x] = "L"
                S.move_to_end(x)
                del Q[x]
                self.lir += 1
                self._rebalance()
            else:
                S[x] = "H"
                S.move_to_end(x)
                Q.move_to_end(x)
            return True
        if self.lir + len(Q) >= self.c:
            ordered = list(Q)
            cands = self._limit_cands(ordered)
            cl_scores = {p: float(len(cands) - r) for r, p in enumerate(cands)}
            v = self._choose(cands, i, classical_scores=cl_scores)
            del Q[v]
            self.book.forget(v)
            if S.get(v) == "H":
                S[v] = "N"
                self.NR[v] = None
                if len(self.NR) > self.c:
                    old, _ = self.NR.popitem(last=False)
                    S.pop(old, None)
        st = S.get(x)
        if st == "N":
            del self.NR[x]
            S[x] = "L"
            S.move_to_end(x)
            self.lir += 1
            self._rebalance()
        elif self.lir < self.llirs:
            S[x] = "L"
            S.move_to_end(x)
            self.lir += 1
        else:
            S[x] = "H"
            S.move_to_end(x)
            Q[x] = None
        return False


HYBRIDS = {
    "H-LRU": HLRU, "H-FIFO": HFIFO, "H-MRU": HMRU, "H-LFU": HLFU, "H-RR": HRR,
    "H-TTL": HTTL, "H-ARC": HARC, "H-2Q": H2Q, "H-LIRS": HLIRS
}

NEEDS_ML = {"ML", "ML-bypass"} | set(HYBRIDS)


def make_policy(name, cap, g, args):
    if name == "LRU": return LRU(cap)
    if name == "MRU": return MRU(cap)
    if name == "LFU": return LFU(cap)
    if name == "FIFO": return FIFO(cap)
    if name == "RR": return RR(cap, seed=args.seed)
    if name == "TTL": return TTL(cap, ttl_s=args.ttl_s, t=g["t_l"])
    if name == "ARC": return ARC(cap)
    if name == "2Q": return TwoQ(cap)
    if name == "LIRS": return LIRS(cap)
    if name in HYBRIDS: return HYBRIDS[name](cap, g, args)
    if name == "ML": return Priority(cap, g["ml_keys"], False, "ML")
    if name == "ML-bypass": return Priority(cap, g["ml_keys"], True, "ML-bypass")
    if name == "OPT": return Priority(cap, g["opt_next"], False, "OPT")
    if name == "OPT-bypass": return Priority(cap, g["opt_next"], True, "OPT-bypass")
    raise ValueError(name)


# =====================================================================================================
# ДАННЫЕ
# =====================================================================================================

def next_use_index(codes: np.ndarray) -> np.ndarray:
    n = len(codes)
    order = np.argsort(codes, kind="stable")
    sc = codes[order]
    nxt_sorted = np.full(n, n + 1, dtype=np.int64)
    same = sc[1:] == sc[:-1]
    nxt_sorted[:-1][same] = order[1:][same]
    out = np.empty(n, dtype=np.int64)
    out[order] = nxt_sorted
    return out


def read_table(path: str, usecols=None) -> pd.DataFrame:
    p = Path(path)
    if p.suffix.lower() == ".parquet":
        return pd.read_parquet(p, columns=usecols)
    return pd.read_csv(p, usecols=usecols, on_bad_lines="warn")


def build_groups(df: pd.DataFrame, pred_log, args) -> dict:
    if "page_key" in df.columns:
        key = df["page_key"].astype(str)
    else:
        key = df["file_id"].astype(str) + ":" + df["page_index"].astype(str)
    gcol = args.group_col
    if gcol == "auto":
        gcol = next((c for c in ("run_id", "source_trace", "workload_id") if c in df.columns), None)
    gvals = df[gcol].astype(str).to_numpy() if gcol else np.full(len(df), "trace")
    ts_all = df["timestamp_ns"].to_numpy(np.int64)
    is_read_all = (df["op"].astype(str).to_numpy() == "read") if "op" in df.columns else np.ones(len(df), bool)
    nxt_all = df["next_access_delta_s"].to_numpy(float) if "next_access_delta_s" in df.columns else None
    key_arr = key.to_numpy()

    groups = {}
    for gname in pd.unique(gvals):
        idx = np.flatnonzero(gvals == gname)
        idx = idx[np.argsort(ts_all[idx], kind="stable")]
        if args.max_events and len(idx) > args.max_events:
            idx = idx[: args.max_events]
        if len(idx) < args.min_events:
            print(f"[skip] {gname}: {len(idx)} событий")
            continue
        codes = pd.factorize(key_arr[idx])[0].astype(np.int64)
        n = len(codes)
        t = (ts_all[idx] - ts_all[idx][0]) / 1e9
        first = np.zeros(n, bool)
        first[np.unique(codes, return_index=True)[1]] = True
        g = dict(
            n=n, uniq=int(codes.max()) + 1, codes=codes.tolist(),
            t=t, t_l=t.tolist(), first=first, is_read=is_read_all[idx],
            opt_next=next_use_index(codes).tolist(), rows=idx,
        )
        if pred_log is not None:
            pred_sec = np.clip(np.expm1(np.asarray(pred_log)[idx].astype(np.float64)), 0, args.cap_s)
            g["pred_sec"] = pred_sec
            g["ml_keys"] = (t + pred_sec).tolist()
        if nxt_all is not None:
            g["true_next"] = nxt_all[idx]
        groups[str(gname)] = g
    return groups


def predict_with_user_model(df: pd.DataFrame, args) -> np.ndarray:
    raise SystemExit(
        "Режим model.pt в этой сборке упрощён.\n"
        "Сохраните предсказания из ноутбука:\n"
        "  np.save('pred_log.npy', y_pred_log)\n"
        "и выберите режим 1 (pred-npy)."
    )


# =====================================================================================================
# СИМУЛЯЦИЯ
# =====================================================================================================

def simulate_one(g, policy_name, cap, args):
    p = make_policy(policy_name, cap, g, args)
    codes = g["codes"]
    first = g["first"]
    is_read = g["is_read"]
    n = g["n"]
    warm = int(args.warmup_frac * n)

    hits = hits_r = 0
    cold_miss = 0
    disk_pages = 0
    flags = np.zeros(n, dtype=np.uint8)

    for i in range(n):
        x = codes[i]
        hit = p.access(x, i)
        if i < warm:
            continue
        if hit:
            hits += 1
            if is_read[i]:
                hits_r += 1
            flags[i] = 1
        else:
            if first[i]:
                cold_miss += 1
            if is_read[i]:
                disk_pages += 1

    counted = max(1, n - warm)
    reads = max(1, int(is_read[warm:].sum()) if warm < n else int(is_read.sum()))
    hr = hits / counted
    hr_rr = hits / max(1, counted - cold_miss) if counted > cold_miss else hr
    rhr = hits_r / reads
    disk_mb = disk_pages * PAGE_BYTES / (1024 * 1024)
    amat = args.t_hit_us * hr + args.t_miss_us * (1 - hr)
    return dict(
        policy=policy_name, hit_ratio=hr, hit_ratio_reref=hr_rr,
        read_hit_ratio=rhr, disk_pages=disk_pages, disk_mb=disk_mb,
        amat_us=amat, n=counted, flags=flags.tobytes(),
    )


def run_all(groups, policies, fracs, args):
    rows = []
    series = {}
    detail = min(fracs, key=lambda f: abs(f - args.detail_frac))

    for gname, g in groups.items():
        uniq = max(1, g["uniq"])
        for frac in fracs:
            cap = max(1, int(round(uniq * frac)))
            ser = {}
            for pol in policies:
                if pol in NEEDS_ML and "ml_keys" not in g:
                    continue
                r = simulate_one(g, pol, cap, args)
                ser[pol] = r.pop("flags")
                r.update(group=gname, frac=frac, capacity=cap, uniq=uniq)
                rows.append(r)
            series[(gname, frac)] = ser
            print(f"[sim] {gname} frac={frac:.3f} cap={cap} done")
    return pd.DataFrame(rows), series, detail


def add_derived(res: pd.DataFrame) -> pd.DataFrame:
    res = res.copy()
    res["gap_closed"] = np.nan
    res["disk_saved_vs_lru_pct"] = np.nan
    for (grp, frac), sub in res.groupby(["group", "frac"]):
        lru = sub.loc[sub.policy == "LRU"]
        opt = sub.loc[sub.policy == "OPT"]
        if len(lru) == 0:
            continue
        hr_lru = float(lru.hit_ratio.iloc[0])
        disk_lru = float(lru.disk_mb.iloc[0])
        hr_opt = float(opt.hit_ratio.iloc[0]) if len(opt) else hr_lru
        denom = hr_opt - hr_lru
        for idx in sub.index:
            hr = res.at[idx, "hit_ratio"]
            if abs(denom) > 1e-12:
                res.at[idx, "gap_closed"] = (hr - hr_lru) / denom
            if disk_lru > 1e-12:
                res.at[idx, "disk_saved_vs_lru_pct"] = 100.0 * (1 - res.at[idx, "disk_mb"] / disk_lru)
    return res


def hybrid_gains(summ: pd.DataFrame, detail: float) -> pd.DataFrame:
    d = summ[np.isclose(summ.frac, detail)].set_index("policy")
    rows = []
    for p in d.index:
        if p in HYBRIDS and p[2:] in d.index:
            b = p[2:]
            hb, hh = float(d.at[b, "hit_ratio"]), float(d.at[p, "hit_ratio"])
            rows.append(dict(base=b, hybrid=p, base_hr=hb, hybrid_hr=hh,
                             delta_pp=100.0 * (hh - hb), delta_rel_pct=100.0 * (hh - hb) / max(hb, 1e-12)))
    return pd.DataFrame(rows).sort_values("delta_pp", ascending=False).reset_index(drop=True) if rows else pd.DataFrame()


def hybrid_sweep(groups, args, frac=0.05, bases=("LRU", "FIFO", "ARC", "2Q", "LIRS"),
                 Ks=(1, 4, 16, 64), Ts=(0.0, 5.0, 60.0), modes=("hard", "soft_weighted", "rank_fusion")):
    # Сетка по K, T и режимам гибрида
    rows = []
    for gname, g in groups.items():
        cap = max(1, int(round(g["uniq"] * frac)))
        for b in bases:
            r0 = simulate_one(g, b, cap, args)
            row = {"group": gname, "policy": b, "cap": cap, "classic": round(r0["hit_ratio"], 4)}
            for mode in modes:
                for K in Ks:
                    for T in Ts:
                        a = SimpleNamespace(**{**vars(args),
                                               "hint_k": K,
                                               "hint_period_s": T,
                                               "hybrid_mode": mode})
                        key = f"{mode}|K={K}|T={T:g}"
                        row[key] = round(simulate_one(g, "H-" + b, cap, a)["hit_ratio"], 4)
            rows.append(row)
    return pd.DataFrame(rows)


# =====================================================================================================
# ГРАФИКИ
# =====================================================================================================

def _style():
    import matplotlib.pyplot as plt
    import seaborn as sns
    sns.set_theme(style="whitegrid")
    return plt, sns


def _base_name(p):
    return p[2:] if p.startswith("H-") else p


def _palette(policies):
    import seaborn as sns
    bases = sorted({_base_name(p) for p in policies})
    cols = sns.color_palette("tab20", n_colors=max(len(bases), 3))
    cmap = {b: cols[i % len(cols)] for i, b in enumerate(bases)}
    return {p: cmap[_base_name(p)] for p in policies}


def _linestyle(p):
    if p.startswith("OPT"):
        return "--"
    if p.startswith("H-"):
        return "-."
    return "-"


def plot_all(res, series, groups, detail, policies, out: Path, args):
    plt, sns = _style()
    order = [p for p in policies if p in res.policy.unique()]
    pal = _palette(order)
    style = {p: _linestyle(p) for p in order}
    lw = {p: (2.8 if (p.startswith("H-") or p in ("ML", "ML-bypass")) else 1.5) for p in order}

    gm = res.groupby(["policy", "frac"])["hit_ratio"].agg(["mean", "std"]).reset_index()
    detail_sub = res[np.isclose(res.frac, detail)]
    gap_order = (
        detail_sub.groupby("policy")["gap_closed"]
        .mean()
        .sort_values(ascending=False)
        .index.tolist()
    )
    order_sorted = [p for p in gap_order if p in res.policy.unique()]

    fig, ax = plt.subplots(figsize=(11, 6))
    for p in order_sorted:
        d = gm[gm.policy == p].sort_values("frac")
        ax.plot(d.frac * 100, d["mean"], style[p], marker="o", ms=4, label=p, color=pal[p], lw=lw[p])
        if d["std"].notna().any():
            ax.fill_between(d.frac * 100, d["mean"] - d["std"].fillna(0), d["mean"] + d["std"].fillna(0),
                            color=pal[p], alpha=0.15)
    ax.set_xscale("log")
    ax.set_xlabel("ёмкость, % уникальных страниц")
    ax.set_ylabel("hit ratio")
    ax.set_title("Сравнение политик (штрих-пунктир: гибрид)")
    ax.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    try:
        plt.show()
    except Exception:
        pass
    plt.close(fig)

    d = res[np.isclose(res.frac, detail)].pivot_table(index="policy", columns="group", values="hit_ratio")
    d = d.reindex([p for p in order_sorted if p in d.index])
    if d.size:
        fig, ax = plt.subplots(figsize=(max(6, 1.3 * len(d.columns) + 2), max(4, 0.45 * len(d) + 2)))
        sns.heatmap(d, annot=True, fmt=".3f", cmap="viridis", ax=ax)
        ax.set_title(f"Hit ratio (ёмкость {detail:.0%})")
        fig.tight_layout()
        try:
            plt.show()
        except Exception:
            pass
        plt.close(fig)

    dd = res[np.isclose(res.frac, detail)].groupby("policy")["disk_saved_vs_lru_pct"].agg(["mean", "std"])
    dd = dd.sort_values("mean", ascending=False)
    dd = dd.reindex([p for p in order_sorted if p in dd.index])
    if len(dd):
        fig, ax = plt.subplots(figsize=(11, 5))
        bars = ax.bar(dd.index.astype(str), dd["mean"], yerr=dd["std"].fillna(0),
                      color=[pal.get(p, "gray") for p in dd.index], edgecolor="black", capsize=3)
        for bar, name in zip(bars, dd.index):
            if str(name).startswith("H-"):
                bar.set_hatch("//")
        ax.axhline(0, color="k", lw=0.8)
        ax.set_ylabel("экономия disk vs LRU, %")
        ax.set_title("Экономия дискового I/O")
        plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
        fig.tight_layout()
        try:
            plt.show()
        except Exception:
            pass
        plt.close(fig)

    print("[plot] Графики отображены")

# ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ СИМУЛЯЦИИ

def simulate_one(g, policy_name, cap, args):
    p = make_policy(policy_name, cap, g, args)
    codes = g["codes"]
    first = g["first"]
    is_read = g["is_read"]
    n = g["n"]
    warm = int(args.warmup_frac * n)

    hits = hits_r = cold_miss = disk_pages = 0
    for i in range(n):
        x = codes[i]
        hit = p.access(x, i)
        if i < warm:
            continue
        if hit:
            hits += 1
            if is_read[i]:
                hits_r += 1
        else:
            if first[i]:
                cold_miss += 1
            if is_read[i]:
                disk_pages += 1

    counted = max(1, n - warm)
    reads = max(1, int(is_read[warm:].sum()) if warm < n else int(is_read.sum()))
    hr = hits / counted
    hr_rr = hits / max(1, counted - cold_miss) if counted > cold_miss else hr
    rhr = hits_r / reads
    disk_mb = disk_pages * PAGE_BYTES / (1024 * 1024)
    amat = args.t_hit_us * hr + args.t_miss_us * (1 - hr)
    return dict(
        policy=policy_name, hit_ratio=hr, hit_ratio_reref=hr_rr,
        read_hit_ratio=rhr, disk_mb=disk_mb, amat_us=amat, n=counted
    )

def add_derived(res: pd.DataFrame) -> pd.DataFrame:
    res = res.copy()
    res["gap_closed"] = np.nan
    res["disk_saved_vs_lru_pct"] = np.nan
    for (grp, frac), sub in res.groupby(["group", "frac"]):
        lru = sub.loc[sub.policy == "LRU"]
        opt = sub.loc[sub.policy == "OPT"]
        if len(lru) == 0:
            continue
        hr_lru = float(lru.hit_ratio.iloc[0])
        disk_lru = float(lru.disk_mb.iloc[0])
        hr_opt = float(opt.hit_ratio.iloc[0]) if len(opt) else hr_lru
        denom = hr_opt - hr_lru
        for idx in sub.index:
            hr = res.at[idx, "hit_ratio"]
            if abs(denom) > 1e-12:
                res.at[idx, "gap_closed"] = (hr - hr_lru) / denom
            if disk_lru > 1e-12:
                res.at[idx, "disk_saved_vs_lru_pct"] = 100.0 * (1 - res.at[idx, "disk_mb"] / disk_lru)
    return res

# ГЛАВНЫЙ ПРОГОН

def run_single(config: SimpleNamespace):

    # 1. Загрузка данных
    df = read_table(config.test_path)
    full_len = len(df)
    if getattr(config, 'split', None) and "split" in df.columns:
        mask = (df["split"].astype(str) == config.split).to_numpy()
    else:
        mask = np.ones(full_len, bool)
    df = df[mask].reset_index(drop=True)

    pred_log = None
    if getattr(config, 'pred_npy', None):
        arr = np.load(config.pred_npy)
        if len(arr) == full_len:
            pred_log = arr[mask]
        elif len(arr) == len(df):
            pred_log = arr
        else:
            raise SystemExit(f"Длина pred_npy ({len(arr)}) не совпадает")

    groups = build_groups(df, pred_log, config)
    if not groups:
        raise SystemExit("Нет групп")

    all_rows = []
    detail = getattr(config, 'detail_frac', 0.05)
    hybrid_names = [p for p in config.policies if p.startswith("H-")]

    # Прогон для единственного K
    K = config.K
    args = SimpleNamespace(**vars(config))
    args.hint_k = K

    for gname, g in groups.items():
        uniq = max(1, g["uniq"])
        for frac in config.fracs:
            cap = max(1, int(round(uniq * frac)))
            for pol in config.policies:
                if pol in NEEDS_ML and "ml_keys" not in g:
                    continue
                r = simulate_one(g, pol, cap, args)
                r.update(group=gname, frac=frac, capacity=cap, K=K)
                all_rows.append(r)

    # Агрегация результатов
    res = pd.DataFrame(all_rows)
    res = add_derived(res)

    cols = ["hit_ratio", "hit_ratio_reref", "read_hit_ratio", "disk_mb",
            "amat_us", "gap_closed", "disk_saved_vs_lru_pct"]
    summ = res.groupby(["frac", "policy"])[cols].mean().reset_index()

    detail_summ = summ[np.isclose(summ.frac, detail)].copy()
    detail_summ = detail_summ.sort_values("gap_closed", ascending=False).reset_index(drop=True)
    detail_summ.insert(0, "rank", range(1, len(detail_summ) + 1))

    # Сравнение гибридов с классикой
    gains_list = []
    sub = detail_summ.set_index("policy")
    for h in hybrid_names:
        base = h[2:]
        if base in sub.index and h in sub.index:
            hb = float(sub.at[base, "hit_ratio"])
            hh = float(sub.at[h, "hit_ratio"])
            gains_list.append({
                "base": base, "hybrid": h,
                "base_hr": hb, "hybrid_hr": hh,
                "delta_pp": 100.0 * (hh - hb),
                "delta_rel_pct": 100.0 * (hh - hb) / max(hb, 1e-12)
            })
    gains_df = pd.DataFrame(gains_list).sort_values("delta_pp", ascending=False)

    return res, gains_df

# res_df (Полные детальные результаты)
# gains_df (Сводка прироста гибридов)

# ВИЗУАЛИЗАЦИЯ

def visualize_results(res_df, gains_df, config):

    sns.set_theme(style="whitegrid", context="notebook", font_scale=1.1)
    plt.rcParams['figure.figsize'] = (12, 6)
    plt.rcParams['figure.dpi'] = 100

    detail = config.detail_frac
    k_val = config.K
    mode = getattr(config, 'hybrid_mode', 'hard')

    print("=" * 80)
    print(f" РЕЗУЛЬТАТЫ СИМУЛЯЦИИ | K={k_val} | Режим: {mode} | Детальная ёмкость: {detail:.0%}")
    print("=" * 80)

    if not gains_df.empty:
        print("\n Эффективность гибридов (сортировка по абсолютному приросту Hit Ratio):")

        # Форматируем числа в проценты для красоты
        styled_gains = gains_df.style.format({
            'base_hr': '{:.2%}',
            'hybrid_hr': '{:.2%}',
            'delta_pp': '{:+.2f}',
            'delta_rel_pct': '{:+.1f}%'
        }).background_gradient(
            subset=['delta_pp'],
            cmap='RdYlGn',  # Красный (плохо) -> Желтый -> Зеленый (хорошо)
            vmin=0, vmax=gains_df['delta_pp'].max() if gains_df['delta_pp'].max() > 0 else 1
        ).set_caption(f"Сравнение с базовой политикой при ёмкости {detail:.0%}")

        display(styled_gains)
    else:
        print("\n️ Нет данных для сравнения гибридов с классикой.")

    print("\n График: Hit Ratio от ёмкости кэша")

    # Определяем порядок политик для легенды (OPT сверху, затем гибриды, затем классика)
    policies_order = []
    if 'OPT' in res_df['policy'].unique(): policies_order.append('OPT')
    hybrids = sorted([p for p in res_df['policy'].unique() if p.startswith('H-')])
    classics = sorted([p for p in res_df['policy'].unique() if not p.startswith('H-') and p != 'OPT'])
    policies_order.extend(hybrids)
    policies_order.extend(classics)

    # Фильтруем только существующие политики
    policies_order = [p for p in policies_order if p in res_df['policy'].unique()]

    plt.figure(figsize=(12, 6))

    # Используем lineplot: он автоматически посчитает среднее и доверительный интервал,
    # если есть несколько групп (group)
    sns.lineplot(
        data=res_df,
        x='frac',
        y='hit_ratio',
        hue='policy',
        hue_order=policies_order,
        marker='o',
        markersize=6,
        linewidth=2.5,
        palette='tab20'
    )

    plt.xscale('log')
    plt.xticks([0.01, 0.02, 0.05, 0.1, 0.2], labels=['1%', '2%', '5%', '10%', '20%'])
    plt.xlabel('Ёмкость кэша (% от уникальных страниц)', fontsize=12)
    plt.ylabel('Hit Ratio', fontsize=12)
    plt.title(f'Сравнение политик кэширования (K={k_val}, режим={mode})', fontsize=14, fontweight='bold')
    plt.legend(title='Политика', bbox_to_anchor=(1.02, 1), loc='upper left', borderaxespad=0.)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

    print("\n График: Доля закрытого разрыва до OPT (Gap Closed)")

    # Берем данные только для detail_frac
    detail_res = res_df[np.isclose(res_df['frac'], detail)].copy()

    # Сортируем по gap_closed
    detail_res = detail_res.sort_values('gap_closed', ascending=False)

    # Создаем цветовую карту: зеленый для >0, серый для <=0
    colors = ['#2ca02c' if x > 0 else '#d62728' for x in detail_res['gap_closed']]

    plt.figure(figsize=(12, 6))
    bars = plt.barh(detail_res['policy'], detail_res['gap_closed'], color=colors, edgecolor='black', alpha=0.8)

    # Добавляем значения на столбцы
    for bar in bars:
        width = bar.get_width()
        plt.text(width + 0.01, bar.get_y() + bar.get_height() / 2,
                 f'{width:.3f}', va='center', fontsize=10)

    plt.axvline(0, color='black', linewidth=1.5)
    plt.axvline(1.0, color='blue', linestyle='--', linewidth=1.5, label='Идеал (уровень OPT)')
    plt.axvline(0.0, color='red', linestyle='--', linewidth=1.5, label='База (уровень LRU)')

    plt.xlabel('Gap Closed (0 = LRU, 1 = OPT)', fontsize=12)
    plt.ylabel('Политика', fontsize=12)
    plt.title(f'Эффективность политик при ёмкости {detail:.0%} (K={k_val})', fontsize=14, fontweight='bold')
    plt.legend(loc='lower right')
    plt.tight_layout()
    plt.show()

    print("\n График: Экономия дискового I/O по сравнению с LRU")

    # Фильтруем и сортируем
    disk_res = detail_res.sort_values('disk_saved_vs_lru_pct', ascending=False)
    disk_colors = ['#1f77b4' if x > 0 else '#d62728' for x in disk_res['disk_saved_vs_lru_pct']]

    plt.figure(figsize=(12, 6))
    bars_disk = plt.barh(disk_res['policy'], disk_res['disk_saved_vs_lru_pct'], color=disk_colors, edgecolor='black',
                         alpha=0.8)

    for bar in bars_disk:
        width = bar.get_width()
        plt.text(width + 0.1, bar.get_y() + bar.get_height() / 2,
                 f'{width:.1f}%', va='center', fontsize=10)

    plt.axvline(0, color='black', linewidth=1.5)
    plt.xlabel('Экономия I/O (%)', fontsize=12)
    plt.ylabel('Политика', fontsize=12)
    plt.title(f'Снижение нагрузки на диск относительно LRU при ёмкости {detail:.0%}', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.show()

    print("\n Визуализация завершена!")
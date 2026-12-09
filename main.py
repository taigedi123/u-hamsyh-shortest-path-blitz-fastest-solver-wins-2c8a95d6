import os
from heapq import heappush, heappop

INF = 1 << 62


def main():
    names = os.listdir('/input')
    name = names[0]
    for f in names:
        if f.endswith('.in'):
            name = f
            break
    cid = name[:-3] if name.endswith('.in') else name
    with open('/input/' + name, 'rb') as fh:
        data = fh.read()
    a = list(map(int, data.split()))
    N = a[0]
    M = a[1]
    Q = a[2]

    adj = [[] for _ in range(N)]
    i = 3
    maxw = 0
    for _ in range(M):
        u = a[i]
        v = a[i + 1]
        w = a[i + 2]
        i += 3
        if w > maxw:
            maxw = w
        adj[u].append((v, w))

    # Group queries by source, then by target (dedupes repeated pairs).
    by_src = {}
    for qi in range(Q):
        s = a[i]
        t = a[i + 1]
        i += 2
        d = by_src.get(s)
        if d is None:
            by_src[s] = {t: [qi]}
        else:
            lst = d.get(t)
            if lst is None:
                d[t] = [qi]
            else:
                lst.append(qi)

    ans = [0] * Q

    for s, tgts in by_src.items():
        # All queries from s are s==t: answer 0, no search.
        if len(tgts) == 1 and s in tgts:
            for qi in tgts[s]:
                ans[qi] = 0
            continue
        if maxw <= 2:
            _dial(s, tgts, adj, N, maxw, ans)
        else:
            _dijkstra(s, tgts, adj, N, ans)

    out = '\n'.join(map(str, ans))
    os.makedirs('/output', exist_ok=True)
    with open('/output/' + cid + '.out', 'w') as fh:
        fh.write(out)
        fh.write('\n')


def _dijkstra(s, tgts, adj, N, ans):
    dist = [INF] * N
    dist[s] = 0
    heap = [(0, s)]
    push = heappush
    pop = heappop
    # Targets are popped out of tgts as they settle; whatever is left at the
    # end is unreachable. Popping also stops a node pushed twice at the same
    # distance from being counted twice.
    lst = tgts.pop(s, None)
    if lst is not None:
        for qi in lst:
            ans[qi] = 0
        if not tgts:
            return
    while heap:
        d, u = pop(heap)
        if d != dist[u]:
            continue
        lst = tgts.pop(u, None)
        if lst is not None:
            for qi in lst:
                ans[qi] = d
            if not tgts:
                return
        au = adj[u]
        for v, w in au:
            nd = d + w
            if nd < dist[v]:
                dist[v] = nd
                push(heap, (nd, v))
    for qlist in tgts.values():
        for qi in qlist:
            ans[qi] = -1


def _dial(s, tgts, adj, N, maxw, ans):
    # Dial's bucket Dijkstra: valid because every edge weight is in [0, maxw]
    # and any shortest simple path uses at most N-1 edges, so no shortest
    # distance exceeds maxw * (N - 1). Candidates above that can never be a
    # shortest distance; the bucket array is sized with maxw of slack so a
    # relaxation past the bound still lands inside it. Bucket index only
    # moves forward, so total scanning is O(maxw * N).
    maxd = maxw * (N - 1) + maxw
    buckets = [[] for _ in range(maxd + 1)]
    dist = [INF] * N
    dist[s] = 0
    buckets[0].append(s)
    lst = tgts.pop(s, None)
    if lst is not None:
        for qi in lst:
            ans[qi] = 0
        if not tgts:
            return
    cur = 0
    while cur <= maxd:
        b = buckets[cur]
        if not b:
            cur += 1
            continue
        u = b.pop()
        if dist[u] != cur:
            continue
        lst = tgts.pop(u, None)
        if lst is not None:
            for qi in lst:
                ans[qi] = cur
            if not tgts:
                return
        for v, w in adj[u]:
            nd = cur + w
            if nd < dist[v]:
                dist[v] = nd
                buckets[nd].append(v)
    for qlist in tgts.values():
        for qi in qlist:
            ans[qi] = -1


main()

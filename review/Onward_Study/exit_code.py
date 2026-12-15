"""Fixed-length code for the predicate: does S contain a member outside E?
IDs in [0,N), sender v omitted, and r >= 1. Shared roster assumed.
This codec handles membership at the generation time, not delivery prediction.
"""
from math import comb
from itertools import combinations

def symbols(n, r):
    assert 3 <= n and 1 <= r < n-1
    return 1 + sum(comb(n-1, j) for j in range(r+1))

def width(n, r):
    return (symbols(n,r)-1).bit_length()

def encode(n, v, stable, r):
    """0=empty, last symbol=overflow, other codes ranked by size then colex."""
    assert 0 <= v < n
    s = sorted(set(stable))
    assert all(0 <= x < n and x != v for x in s)
    last = symbols(n,r)-1
    if len(s) > r:
        return last
    return int(sum(comb(n-1, j) for j in range(len(s))) +
               sum(comb(int(x)-int(x>v), j) for j,x in enumerate(s,1)))

def decode(n, v, code, r):
    if not (0 <= v < n and 0 <= code < symbols(n,r)):
        raise ValueError('unassigned symbol or invalid sender')
    if code == symbols(n,r)-1:
        return None
    k = 0
    while code >= comb(n-1,k):
        code -= comb(n-1,k)
        k += 1
    out = set()
    a = n-2
    for j in range(k,0,-1):
        while comb(a,j) > code:
            a -= 1
        code -= comb(a,j)
        out.add(a+int(a>=v))
        a -= 1
    return out

def decision(n, v, code, r, excluded):
    s = decode(n, v, code, r)
    # An overflow when len(excluded)>r is a deliberate optimistic approximation.
    return s is None or bool(s - set(excluded))

def verify():
    tests = 0
    for n in range(3,10):
        v = n//2
        ids = [i for i in range(n) if i != v]
        sets = [set(q) for j in range(n) for q in combinations(ids,j)]
        for r in range(1,min(n-2,3)+1):
            queries = [e for e in sets if 1 <= len(e) <= r]
            rows = set()
            for s in sets:
                code = encode(n,v,s,r)
                assert decode(n,v,code,r) == (None if len(s)>r else s)
                row = tuple(bool(s-e) for e in queries)
                assert tuple(decision(n,v,code,r,e) for e in queries) == row
                rows.add(row)
                tests += len(row)
            assert len(rows) == symbols(n,r)
    for n in (16,24,32):
        for r in (1,2):
            print(n, r, symbols(n,r), width(n,r))
            for v in range(n):
                for c in range(symbols(n,r)-1):
                    assert encode(n,v,decode(n,v,c,r),r) == c
    print('predicate checks:',tests)
    assert decision(5,0,encode(5,0,{1,2},1),1,{1,2})  # counterexample outside guarantee
    try:
        decode(24,0,31,1)
    except ValueError:
        print('reserved symbol rejected, out-of-domain counterexample confirmed')
    else:
        raise AssertionError
if __name__=='__main__':
    verify()

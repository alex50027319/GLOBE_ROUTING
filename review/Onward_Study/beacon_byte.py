"""One proposed byte, for 3..32 nodes. No packet path is passed to pack().
Inputs are confirmed distinct neighbors' LETs, already evaluated at beacon
generation, in seconds. Rhythm, timestamps, roster and link confirmation
are service dependencies; none is carried by this extension byte.
"""
from math import isfinite
from exit_code import encode, decode

BINS = (0.0, 0.5, 1.0, 2.0)

def pack(n, v, lifetimes, horizon, period):
    if not (3 <= n <= 32 and 0 <= v < n and horizon>0 and period>0
            and isfinite(horizon) and isfinite(period)):
        raise ValueError('configuration')
    first = second = -1.0
    best = None
    for w, t in lifetimes.items():
        if not (0 <= w < n and w != v and isfinite(t) and t >= 0):
            raise ValueError('input record')
        if t > first:
            second, first, best = first, t, w
        elif t > second:
            second = t
    if first < horizon:
        return bytes([0])
    if second < horizon:
        code, bound = encode(n,v,[best],1), first
    else:
        code, bound = n, second  # overflow value for r=1
    q = max(i for i,b in enumerate(BINS) if bound >= horizon + period*b)
    return bytes([(q << 6) | code])

def read(n, v, payload, excluded, age, period, cautious=False):
    """Return (bit or None, possible overflow ambiguity). Receiver checks integrity,
    sequence freshness, roster version and link validity before calling.
    Empty sets have no positive lifetime witness, and expire after half a period.
    """
    if not (3 <= n <= 32 and 0 <= v < n and len(payload)==1
            and isfinite(age) and isfinite(period) and age>=0 and period>0):
        return None, False
    code, q = payload[0] & 63, payload[0] >> 6
    if code > n or (code == 0 and q):
        return None, False
    if age > period*(BINS[q] if code else 0.5):
        return None, False
    s = decode(n,v,code,1)
    e = set(excluded)
    if s is None:
        ambiguous = len(e)>1
        return (None if cautious and ambiguous else 1), ambiguous
    return int(bool(s-e)), False

def tests():
    # Same advertisement for all receivers, including the only stable neighbor.
    msg = pack(24,0,{1:2,2:.02},1,.5)
    assert len(msg)==1 and read(24,0,msg,[1],0,.5)==(0,False)
    assert read(24,0,msg,[2],1,.5)==(1,False)
    assert read(24,0,msg,[2],1.001,.5)==(None,False)
    empty = pack(24,0,{},1,.5)
    assert read(24,0,empty,[2],0,.5)==(0,False)
    assert read(24,0,empty,[2],.251,.5)==(None,False)
    for invalid in (b'',b'xx',bytes([63]),bytes([64])):
        assert read(24,0,invalid,[2],0,.5)==(None,False)
    multi = pack(32,3,{0:3,31:1.25},1,.5)
    assert read(32,3,multi,[31],.25,.5)==(1,False)
    assert read(32,3,multi,[31],.251,.5)==(None,False)
    assert read(32,3,multi,[0,31],0,.5)==(1,True)
    assert read(32,3,multi,[0,31],0,.5,True)==(None,True)
    import itertools
    total = 0
    for v in range(6):
        ids = [j for j in range(6) if j!=v]
        for times in itertools.product((.99,1.,1.25,2.5),repeat=len(ids)):
            table = dict(zip(ids,times))
            msg = pack(6,v,table,1,.5)
            for u in ids:
                bit, unknown = read(6,v,msg,[u],0,.5)
                assert not unknown and bit==any(t>=1 for j,t in table.items() if j!=u)
                total += 1
                for dt in (.25,.5,1):
                    b,_ = read(6,v,msg,[u],dt,.5)
                    if b==1:
                        assert any(t>=1+dt for j,t in table.items() if j!=u)
    print('byte codec OK, exact single-exclusion checks:',total)
if __name__ == '__main__':
    tests()

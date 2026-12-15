"""Use the established isolation and rollout format without modifying prior files."""
from pathlib import Path
import sys
import os
from implementations.echo_rl.simulate import main

if __name__=='__main__':
    # A private run directory lets the original launcher execute the new binary.
    base=Path(sys.argv[1]).resolve()
    root=base/'new'
    root.mkdir(exist_ok=True)
    for name,source in [('traces','traces'),('sim','flare'),('old.dat','old.dat'),
                        ('new.dat','new.dat'),('switch.dat','switch.dat')]:
        path=root/name
        if not path.is_symlink():path.symlink_to(base/source)
        assert path.resolve()==(base/source).resolve()
    sys.argv[1]=str(root)
    main()

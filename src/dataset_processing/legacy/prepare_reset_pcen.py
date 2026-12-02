"""Explicit historical reset-PCEN reproduction into a new, unused output directory."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from data_sugment_MFCC import main

if __name__=='__main__':
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument('--output-dir',type=Path)
    args,_=parser.parse_known_args()
    if not any(flag in sys.argv for flag in ('-h','--help')):
        if args.output_dir is None:raise SystemExit('Historical replay requires --output-dir with a new versioned directory')
        if args.output_dir.exists():raise FileExistsError('Published legacy caches are immutable; use a new output directory')
    if '--legacy-reset' not in sys.argv:sys.argv.append('--legacy-reset')
    main(default_feature='pcen',default_output_dir=args.output_dir)

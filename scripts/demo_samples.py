"""Export synthetic images for the web dashboard."""
from pathlib import Path
from inspectai.data import synthetic

def main():
    out = Path('runs/samples')
    out.mkdir(parents=True, exist_ok=True)
    for kind in ('good', 'scratch', 'stain', 'missing'):
        synthetic(2000, kind)[0].save(out / (kind + '.png'))
    print('Sample images saved to', out)

if __name__ == '__main__':
    main()

"""Run the three Recommender System parts and display only major results.

Part 2 depends on Part 1, and Part 3 depends on both earlier parts.
Original recommendation/evaluation functions and variable names are preserved.
"""

import argparse
import contextlib
import io
import os
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PARTS = ("part1", "part2", "part3")


def display_in_terminal(value):
    """Keep compatibility with any original notebook display statements."""
    if hasattr(value, "to_string"):
        print(value.to_string())
    else:
        print(value)


def show_table(title, value, columns=None, sort=None):
    if value is None:
        return
    print(f"\n{title}")
    table = value.copy() if hasattr(value, "copy") else value
    if columns is not None:
        table = table[columns]
    if sort is not None:
        table = table.sort_values(sort)
    if hasattr(table, "round"):
        table = table.round(4)
    if hasattr(table, "to_string"):
        print(table.to_string(index=False))
    else:
        print(table)


def print_summary(part, ctx):
    """Only the core academic results; all detailed CSVs/figures are still saved."""
    print("\n" + "=" * 64)
    print(f"{part.upper()} — REQUIRED RESULTS")
    print("=" * 64)
    if part == 'part1':
        print(f"Dataset: {ctx['n_users']:,} users, {ctx['n_items']:,} rated movies, "
              f"{ctx['n_interactions']:,} ratings; density {ctx['density']*100:.2f}%")
        print(f"Train: {len(ctx['train']):,} | Validation: {len(ctx['validation']):,} "
              f"| Test: {len(ctx['test']):,}")
        print(f"Temporal cutoffs: {ctx['train_cut_date']} / {ctx['val_cut_date']}")
        print(f"Chosen Item-kNN: {ctx['best_similarity']}, k={ctx['best_k']}")
        show_table('Final test — popular baselines and Item-kNN', ctx.get('final_results'))
    elif part == 'part2':
        show_table('Validation — chosen model configurations',ctx.get('p2_best'),
                   ['Model','Params','NDCG@10','Coverage'])
        show_table('Final test — all six recommendation models',ctx.get('p2_all_test'))
        show_table('Paired comparisons — 95% confidence intervals',ctx.get('p2_ci_table'))
        ablation=ctx.get('p2_ablation')
        if ablation is not None:
            pivot=ablation.pivot(index='TrainingFraction',columns='Model',values='NDCG@10')
            show_table('Sparsity ablation — validation NDCG@10',pivot.reset_index())
        disagg=ctx.get('p2_disagg')
        if disagg is not None:
            pivot=disagg.pivot_table(index=['Dimension','Group'],columns='Model',
                                    values='NDCG@10',aggfunc='first')
            show_table('Group results — test NDCG@10',pivot.reset_index())
    elif part == 'part3':
        print(f"Chosen MMR lambda (validation): {ctx['p3_chosen_lambda']:.2f}")
        show_table('Validation — MMR accuracy/diversity frontier', ctx.get('p3_validation_table'),
                   ['Lambda','Users','NDCG@10','IntraListDiversity','Coverage','Gini','CalibrationError'])
        show_table('Final test — MMR versus Item-kNN', ctx.get('p3_test_table'),
                   ['Method','Users','Precision@10','Recall@10','NDCG@10',
                    'IntraListDiversity','Coverage','Gini','CalibrationError'])
        show_table('Paired bootstrap — MMR minus baseline NDCG@10',ctx.get('p3_bootstrap'))
    output_dir=ROOT/f'{part}_results'
    files=sorted(p.name for p in output_dir.glob('*') if p.suffix.lower() in ('.csv','.png'))
    print(f"\nSaved: {len(files)} CSV/figure files in {output_dir.name}/")


def main():
    parser=argparse.ArgumentParser(description='Run MovieLens 1M Parts 1–3 with concise results')
    parser.add_argument('--data-dir',default='data/ml-1m',help='Path to MovieLens 1M files')
    parser.add_argument('--part', choices=('1','2','3','all'), default='all',
                        help='Run through the chosen part, or all parts')
    parser.add_argument('--verbose',action='store_true',
                        help='Also show original per-cell notebook prints (debugging only)')
    args=parser.parse_args()

    data_dir=Path(args.data_dir).expanduser()
    if not data_dir.is_absolute():
        data_dir=ROOT/data_dir
    data_dir=data_dir.resolve()
    for filename in ('ratings.dat','movies.dat','users.dat'):
        if not (data_dir/filename).is_file():
            parser.error(f'Missing dataset file: {data_dir/filename}')

    os.chdir(ROOT)
    os.environ['RECSYS_DATA_DIR']=str(data_dir)
    os.environ.setdefault('MPLBACKEND','Agg')
    ctx={'__name__':'__main__','__builtins__':__builtins__,
         'display':display_in_terminal}
    target=3 if args.part=='all' else int(args.part)
    print('Recommender Systems — MovieLens 1M')

    for part in PARTS[:target]:
        script=ROOT/part/f'{part}.py'
        print(f'\nRunning {part.upper()}...', flush=True)
        try:
            source=script.read_text(encoding='utf-8')
            if args.verbose:
                exec(compile(source,str(script),'exec'),ctx,ctx)
            else:
                with contextlib.redirect_stdout(io.StringIO()):
                    exec(compile(source,str(script),'exec'),ctx,ctx)
        except Exception:
            print(f'ERROR in {part}: {script}',file=sys.stderr)
            traceback.print_exc()
            return 1
        print_summary(part,ctx)

    print('\nCompleted. Detailed CSVs and figures are saved in part*_results/.')
    return 0


if __name__=='__main__':
    raise SystemExit(main())

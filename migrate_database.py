#!/usr/bin/env python3
"""Build the SQLite database (default outputs/traces.db) from the pipeline pickles.

Ingests traces with token-length and redundancy metrics, backtracking judgments, and transfer-utility (PU) rollouts,
then builds the FOTU/SOTU cache tables.

Usage:
    python migrate_database.py --all                      # everything
    python migrate_database.py --all --dataset math       # one dataset
    python migrate_database.py --pu-only                  # PU rollouts (+ cache)
    python migrate_database.py --rebuild-cache            # cache tables only
    python migrate_database.py --all --force              # move the existing DB to a backup and rebuild
"""

import sys
import argparse
import logging
from pathlib import Path
from datetime import datetime
from typing import Any, Dict, List

# Add src to path
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT / 'src'))

from viz.db_backend import migrate_pickle_to_db, migrate_pu_data, migrate_backtracking_data, TraceDB

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def print_banner(title):
    print()
    print("=" * 80)
    print(f"  {title}")
    print("=" * 80)
    print()
    sys.stdout.flush()


def get_db_stats(db: TraceDB):
    """Get database statistics"""
    cursor = db.conn.cursor()
    
    stats = {}
    
    # Traces
    cursor.execute("SELECT COUNT(*) as count FROM traces")
    stats['traces'] = cursor.fetchone()['count']
    
    # PU tables - just count tables, not records (too slow)
    cursor.execute("""
        SELECT COUNT(*) as count FROM sqlite_master 
        WHERE type='table' AND name LIKE 'pu_%'
        AND name NOT LIKE 'pu_%_bins'
    """)
    stats['pu_tables'] = cursor.fetchone()['count']
    stats['pu_records'] = 0  # Skip slow count
    stats['pu_students'] = stats['pu_tables']  # Each table = one student
    stats['pu_teachers'] = 0  # Skip slow count
    
    # Cache tables
    try:
        cursor.execute("SELECT COUNT(*) as count FROM pu_percentage_bins")
        stats['pct_bins'] = cursor.fetchone()['count']
    except:
        stats['pct_bins'] = 0
    
    try:
        cursor.execute("SELECT COUNT(*) as count FROM pu_absolute_bins")
        stats['abs_bins'] = cursor.fetchone()['count']
    except:
        stats['abs_bins'] = 0
    
    return stats


def print_stats(db: TraceDB):
    """Print database statistics"""
    stats = get_db_stats(db)
    
    print("\n📊 Database Statistics:")
    print(f"   Traces:           {stats['traces']:,}")
    print(f"   PU Tables:        {stats['pu_tables']}")
    print(f"   PU Students:      {stats['pu_students']}")
    print(f"   Percentage Bins:  {stats['pct_bins']:,}")
    print(f"   Absolute Bins:    {stats['abs_bins']:,}")
    print()


def migrate_teacher_scores(db: TraceDB, dataset_name=None):
    """Populate teacher_score in the single-table pedagogical_utility layout (not used by --all)."""
    print_banner("Migrating Teacher Scores (Denormalization)")
    
    cursor = db.conn.cursor()
    
    # Check if column exists
    cursor.execute("PRAGMA table_info(pedagogical_utility)")
    columns = [row['name'] for row in cursor.fetchall()]
    
    if 'teacher_score' not in columns:
        print("Adding teacher_score column...")
        cursor.execute("ALTER TABLE pedagogical_utility ADD COLUMN teacher_score REAL")
        db.conn.commit()
        print("✓ Column added")
    
    # Check how many records need migration
    cursor.execute("SELECT COUNT(*) as count FROM pedagogical_utility WHERE teacher_score IS NULL")
    null_count = cursor.fetchone()['count']
    
    if null_count == 0:
        print("✓ All teacher scores already populated")
        return
    
    print(f"Found {null_count:,} records to populate")
    sys.stdout.flush()
    
    # Populate teacher_score using temp table with JOIN (much faster than correlated subquery)
    print(f"Creating temporary lookup table...")
    sys.stdout.flush()
    
    # Create temp table with teacher scores
    cursor.execute("""
        CREATE TEMPORARY TABLE IF NOT EXISTS temp_teacher_scores AS
        SELECT 
            pu.id as pu_id,
            t.score as teacher_score
        FROM pedagogical_utility pu
        INNER JOIN traces t ON 
            t.dataset = pu.dataset 
            AND t.model = pu.teacher_model 
            AND t.trace_index = pu.trace_index
        WHERE pu.teacher_score IS NULL
    """)
    
    temp_count = cursor.execute("SELECT COUNT(*) FROM temp_teacher_scores").fetchone()[0]
    print(f"  Created lookup for {temp_count:,} records")
    sys.stdout.flush()
    
    # Now do fast update from temp table
    print(f"Updating pedagogical_utility table...")
    sys.stdout.flush()
    
    cursor.execute("""
        UPDATE pedagogical_utility
        SET teacher_score = (
            SELECT teacher_score 
            FROM temp_teacher_scores 
            WHERE temp_teacher_scores.pu_id = pedagogical_utility.id
        )
        WHERE id IN (SELECT pu_id FROM temp_teacher_scores)
    """)
    
    db.conn.commit()
    
    # Drop temp table
    cursor.execute("DROP TABLE temp_teacher_scores")
    
    print(f"✓ Populated {cursor.rowcount:,} teacher scores")
    sys.stdout.flush()
    
    # Create index if it doesn't exist
    print("Creating index on teacher_score...")
    cursor.execute("""
        CREATE INDEX IF NOT EXISTS idx_pu_teacher_score 
        ON pedagogical_utility(dataset, teacher_model, student_model, teacher_score)
    """)
    db.conn.commit()
    print("✓ Index created")


def rebuild_cache(db: TraceDB, dataset_name=None, smoke_teachers: int = None):
    """Rebuild TU/PU cache tables from split PU tables.
    
    Args:
        db: Database connection
        dataset_name: Specific dataset to rebuild, or None for all
        smoke_teachers: If set, limit to up to N teachers per PU table (best-effort).
    """
    import numpy as np
    from collections import defaultdict
    
    print_banner("Rebuilding Cache Tables (Split Table Strategy)")
    
    cursor = db.conn.cursor()
    
    # Get all PU split tables: pu_{dataset}_{student}.
    # NOTE: This must exclude cache/meta tables like pu_trace_metrics and pu_regression_cache,
    # which do not have the split-table schema.
    cursor.execute(
        """
        SELECT name FROM sqlite_master
        WHERE type='table'
          AND name LIKE 'pu_%'
          AND name NOT LIKE 'pu_%_bins'
          AND name NOT IN ('pu_trace_metrics', 'pu_regression_cache')
        """
    )
    candidate_tables = [row['name'] for row in cursor.fetchall()]

    allowed_datasets = {'math', 'gpqa', 'connections', 'lsat'}
    pu_tables: List[str] = []
    for name in candidate_tables:
        parts = name.split('_', 2)
        if len(parts) < 3:
            continue
        if parts[0] != 'pu':
            continue
        if parts[1] not in allowed_datasets:
            continue
        pu_tables.append(name)
    
    logger.info(f"Found {len(pu_tables)} PU tables")
    print(f"📦 Processing {len(pu_tables)} PU tables...")
    sys.stdout.flush()
    
    # Teachers whose bins are cached. Listed explicitly because DISTINCT over the large PU tables is slow;
    # add new teachers here, in the format stored in the PU tables (org_model, underscores instead of slashes).
    KNOWN_TEACHERS = [
        'Qwen_QwQ-32B',
        'Qwen_Qwen3-0.6B',
        'Qwen_Qwen3-32B',
        'Qwen_Qwen3-4B',
        'Qwen_Qwen3-8B',
        'deepseek-ai_DeepSeek-R1-Distill-Qwen-32B',
        'deepseek-ai_deepseek-r1-0528',
        'deepseek-r1-0528',
        'google_gemma-3-12b-it',
        'google_gemma-3-27b-it',
        'gpt-5',
        'meta-llama_Meta-Llama-3.1-70B-Instruct',
        'meta-llama_Meta-Llama-3.1-8B-Instruct',
        'mistralai_Magistral-Small-2509',
        'moonshotai_kimi-k2-thinking',
        'nvidia_Llama-3.1-Nemotron-Nano-8B-v1',
        'nvidia_OpenReasoning-Nemotron-32B',
        'openai_gpt-oss-120b',
        'openai_gpt-oss-20b'
    ]

    def _pick_smoke_teachers_for_table(table: str, limit: int) -> List[str]:
        """Pick up to `limit` teachers present in the split PU table (for smoke runs)."""
        if not limit or limit <= 0:
            return []
        try:
            cursor.execute(
                f"SELECT teacher_model FROM {table} GROUP BY teacher_model LIMIT ?",
                (int(limit),),
            )
            rows = cursor.fetchall()
            found = [r['teacher_model'] for r in rows if r and r['teacher_model']]
            return found[: int(limit)]
        except Exception as e:
            logger.warning(f"Smoke teacher selection failed for {table}: {e}")
            return []
    
    # For each PU table, use known teachers list
    all_combinations = []
    for i, table_name in enumerate(pu_tables, 1):
        # Extract dataset and student from table name: pu_math_llama_3_2_1b_instruct
        parts = table_name.split('_', 2)  # Split into ['pu', 'dataset', 'student']
        if len(parts) < 3:
            continue
        dataset = parts[1]
        student_short = parts[2]
        
        # Skip if not the requested dataset
        if dataset_name and dataset != dataset_name:
            continue
        
        print(f"[{i}/{len(pu_tables)}] Processing {table_name}...")
        sys.stdout.flush()
        
        # For smoke runs, prefer teachers that actually exist in the split table.
        teachers = KNOWN_TEACHERS
        if smoke_teachers is not None:
            picked = _pick_smoke_teachers_for_table(table_name, smoke_teachers)
            if picked:
                teachers = picked
            else:
                teachers = KNOWN_TEACHERS[: int(smoke_teachers)]
            print(f"  → Smoke mode: using {len(teachers)} teachers")
        else:
            print(f"  → Using {len(teachers)} known teachers")
        sys.stdout.flush()
        
        for teacher_model in teachers:
            all_combinations.append((dataset, teacher_model, table_name, student_short))
    
    logger.info(f"Found {len(all_combinations)} dataset/teacher combinations to cache")
    print(f"\n✓ Total: {len(all_combinations)} combinations to cache")
    sys.stdout.flush()
    
    def get_short_name(full_name):
        """Extract short name from full model path"""
        if '/' in full_name:
            parts = full_name.split('/')[-1]
        else:
            parts = full_name
        
        for suffix in ['-Instruct', '-instruct', '-Chat', '-chat']:
            if parts.endswith(suffix):
                parts = parts[:-len(suffix)]
        
        return parts
    
    # Process each combination
    for i, (dataset, teacher_model, table_name, student_short) in enumerate(all_combinations, 1):
        teacher_short_name = get_short_name(teacher_model)
        
        progress_pct = (i / len(all_combinations)) * 100
        print(f"\n[{i}/{len(all_combinations)} - {progress_pct:.1f}%] Caching {dataset}/{teacher_model}/{student_short}")
        logger.info(f"[{i}/{len(all_combinations)}] Caching {dataset}/{teacher_model}/{student_short}")
        sys.stdout.flush()
        
        try:
            print(f"  → Building percentage bins...")
            sys.stdout.flush()
            # Build percentage bins cache from split table
            _build_percentage_cache_split(db, dataset, teacher_model, teacher_short_name, student_short, table_name)
            
            print(f"  → Building regression cache...")
            sys.stdout.flush()
            _build_pu_regression_cache_split(db, dataset, teacher_model, teacher_short_name, student_short, table_name)
            
            print(f"  ✓ Complete")
            sys.stdout.flush()
            
        except Exception as e:
            import traceback
            logger.error(f"Error caching {dataset}/{teacher_model}/{student_short}: {e}")
            logger.error(traceback.format_exc())
            print(f"  ✗ Error: {e}")
            print(traceback.format_exc())
            sys.stdout.flush()
            continue
    
    print("\n✓ Cache rebuild complete!")
    logger.info("Cache rebuild complete!")
    sys.stdout.flush()


def _build_pu_regression_cache_split(db, dataset, teacher_model, teacher_short_name, student_short, table_name):
    """Build regression cache from trace-level TU metrics.

    Unified definition:
    - trace_regression_rate is strict-decrease rate on the observed sampled sequence.
    - regression_percentage stored in pu_regression_cache is:
        100 * mean(trace_regression_rate)
    """
    cursor = db.conn.cursor()

    cursor.execute(
        """
        SELECT trace_regression_rate, n_samples
        FROM pu_trace_metrics
        WHERE dataset = ?
          AND teacher_model = ?
          AND student_model = ?
          AND teacher_score > 0.5
          AND trace_regression_rate IS NOT NULL
          AND n_samples IS NOT NULL
          AND n_samples >= 2
        """,
        (dataset, teacher_model, student_short),
    )

    rates = []
    total_regressions = 0
    regressed_questions = 0
    total_questions = 0
    for r in cursor.fetchall():
        rate = float(r['trace_regression_rate'])
        n_samples = int(r['n_samples'] or 0)
        if n_samples < 2:
            continue
        total_questions += 1
        rates.append(rate)
        est_regressions = int(round(rate * (n_samples - 1)))
        total_regressions += est_regressions
        if est_regressions > 0:
            regressed_questions += 1

    regression_percentage = (100.0 * (sum(rates) / len(rates))) if rates else 0.0
    avg_regressions_per_question = (total_regressions / total_questions) if total_questions else 0.0

    cursor.execute(
        """
        INSERT OR REPLACE INTO pu_regression_cache
        (dataset, teacher_model, teacher_short_name, student_model,
         total_questions, regressed_questions, regression_percentage,
         total_regressions, avg_regressions_per_question)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            dataset,
            teacher_model,
            teacher_short_name,
            student_short,
            total_questions,
            regressed_questions,
            float(regression_percentage),
            total_regressions,
            float(avg_regressions_per_question),
        ),
    )
    db.conn.commit()


def _build_percentage_cache_split(db, dataset, teacher_model, teacher_short_name, student_short, table_name):
    """Build unified percentage TU bins from split PU table (trace-weighted)."""
    import math
    from collections import defaultdict

    from src.utils.tu_unification import PURow, RIGHT_EDGE_GRID, compute_trace_curve, aggregate_teacher_curve

    cursor = db.conn.cursor()

    # Load all PU rows for this (dataset, teacher, student), teacher-correct-only.
    cursor.execute(
        f"""
        SELECT trace_index, percentage_complete, score, num_steps, teacher_score
        FROM {table_name}
        WHERE teacher_model = ?
          AND teacher_score > 0.5
        ORDER BY trace_index ASC, num_steps ASC
        """,
        (teacher_model,),
    )
    rows = cursor.fetchall()
    if not rows:
        return

    per_trace: Dict[int, List[PURow]] = defaultdict(list)
    per_trace_teacher_score: Dict[int, float] = {}
    for r in rows:
        ti = int(r['trace_index'])
        per_trace[ti].append(
            PURow(
                percentage_complete=float(r['percentage_complete'] or 0.0),
                score=float(r['score'] or 0.0),
                num_steps=int(r['num_steps'] or 0),
            )
        )
        if ti not in per_trace_teacher_score:
            per_trace_teacher_score[ti] = float(r['teacher_score'] or 0.0)

    def _pct_to_right_edge_bin(pct_complete: float) -> int:
        """Map percentage_complete to the right-edge bin in {2,4,...,100}.

        Handles both fraction (0..1) and percent (0..100) inputs.
        """
        try:
            p = float(pct_complete or 0.0)
        except Exception:
            p = 0.0
        if p <= 1.0001:
            p *= 100.0
        p = max(0.0, min(100.0, p))
        b = int(math.ceil(p / 2.0) * 2)
        if b < 2:
            b = 2
        if b > 100:
            b = 100
        return b

    trace_curves: List[Dict[str, Any]] = []
    hazard_counts: Dict[int, int] = {int(x): 0 for x in RIGHT_EDGE_GRID}

    # Persist trace-level metrics.
    for trace_index, prow_list in per_trace.items():
        # First-correct bin for hazard mass (event-time distribution).
        first_correct = None
        for prow in prow_list:
            try:
                if float(prow.score or 0.0) > 0.5:
                    pc = float(prow.percentage_complete or 0.0)
                    if first_correct is None or pc < first_correct:
                        first_correct = pc
            except Exception:
                continue
        if first_correct is not None:
            b = _pct_to_right_edge_bin(first_correct)
            hazard_counts[b] = int(hazard_counts.get(b, 0)) + 1

        tc = compute_trace_curve(prow_list, dataset=dataset, grid=RIGHT_EDGE_GRID)
        trace_curves.append(tc)

        cursor.execute(
            """
            INSERT OR REPLACE INTO pu_trace_metrics
            (dataset, teacher_model, student_model, trace_index,
             trace_fotu, trace_regression_rate, max_bin, n_samples, teacher_score)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                dataset,
                teacher_model,
                student_short,
                int(trace_index),
                tc.get('trace_fotu'),
                tc.get('trace_regression_rate'),
                tc.get('max_observed_x'),
                tc.get('n_samples'),
                per_trace_teacher_score.get(trace_index),
            ),
        )

    # Aggregate to teacher-level curve (per student).
    agg = aggregate_teacher_curve(trace_curves, grid=RIGHT_EDGE_GRID)
    total_traces = int(len(per_trace) or 0)
    for b in agg['bins']:
        x = int(b['bin_center'])
        mean = b.get('mean_correct')
        std = b.get('std_correct')
        count_traces = int(b.get('count_traces') or 0)
        if mean is None or std is None or count_traces <= 0:
            continue
        h_count = int(hazard_counts.get(x, 0) or 0)
        h_prob = float(h_count / total_traces) if total_traces else 0.0
        cursor.execute(
            """
            INSERT OR REPLACE INTO pu_percentage_bins
            (dataset, teacher_model, teacher_short_name, student_model,
             bin_center, mean_correct, std_correct, count,
             hazard_prob, hazard_count)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                dataset,
                teacher_model,
                teacher_short_name,
                student_short,
                x,
                float(mean),
                float(std),
                count_traces,
                float(h_prob),
                int(h_count),
            ),
        )

    db.conn.commit()


def _build_absolute_cache_split(db, dataset, teacher_model, teacher_short_name, student_short, table_name):
    """Deprecated: absolute TU mode is removed (kept as a stub for compatibility)."""
    return


def _old_build_percentage_cache(db, dataset, teacher_model, teacher_short_name, student_model):
    """Unused stub; see _build_percentage_cache_split."""
    pass


def _old_build_absolute_cache_with_student(db, dataset, teacher_model, teacher_short_name, student_model):
    """Unused stub."""
    pass


def _old_migrate_teacher_scores(db: TraceDB, dataset_name=None):
    """Unused stub; teacher scores are filled during PU migration."""
    pass


def main():
    parser = argparse.ArgumentParser(
        description='Unified database migration script',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    
    # What to migrate
    parser.add_argument('--all', action='store_true',
                       help='Migrate all data (traces + PU + rebuild cache)')
    parser.add_argument('--traces-only', action='store_true',
                       help='Migrate only traces/efficiency/redundancy')
    parser.add_argument('--pu-only', action='store_true',
                       help='Migrate only pedagogical utility data')
    parser.add_argument('--backtracking-only', action='store_true',
                       help='Migrate only backtracking analysis data')
    parser.add_argument('--rebuild-cache', action='store_true',
                       help='Only rebuild cache tables (skip migration)')
    
    # Filters
    parser.add_argument('--dataset', type=str,
                       help='Migrate specific dataset only (connections/gpqa/math)')
    parser.add_argument('--model', type=str,
                       help='Migrate specific model only (requires --dataset)')
    
    parser.add_argument(
        '--db_path',
        type=str,
        default=None,
        help='Path to SQLite database (default: outputs/traces.db). Useful for subset DBs.',
    )
    # Options
    parser.add_argument('--force', action='store_true',
                       help='Force re-migration (delete existing database)')
    parser.add_argument('--skip-cache', action='store_true',
                       help='Skip cache rebuild after migration')

    # Smoke testing
    parser.add_argument('--smoke-teachers', type=int, default=None,
                       help='Limit cache rebuild to N teachers per PU table (for smoke tests)')
    
    args = parser.parse_args()
    
    # Validate arguments
    if args.model and not args.dataset:
        parser.error('--model requires --dataset')
    
    if not any([args.all, args.traces_only, args.pu_only, args.backtracking_only, args.rebuild_cache]):
        parser.error('Must specify one of: --all, --traces-only, --pu-only, --backtracking-only, --rebuild-cache')
    
    # Start
    start_time = datetime.now()
    print_banner("Unified Database Migration")
    
    db_path = Path(args.db_path) if args.db_path else (PROJECT_ROOT / 'outputs' / 'traces.db')
    import viz.db_backend as _dbb
    _dbb.DB_PATH = db_path  # the migrate_* helpers open TraceDB() with the module default
    
    # Handle force flag
    if args.force and db_path.exists():
        logger.warning(f"Deleting existing database: {db_path}")
        backup_path = db_path.parent / f"traces.db.backup_{start_time.strftime('%Y%m%d_%H%M%S')}"
        db_path.rename(backup_path)
        logger.info(f"Backup created: {backup_path}")
    
    # Initialize database
    db = TraceDB(str(db_path))
    db.initialize_schema()
    
    # Get initial stats
    if db_path.exists():
        logger.info("Database exists. Will perform incremental update.")
        print_stats(db)
    
    # Migrate traces
    if args.all or args.traces_only:
        print_banner("Migrating Traces + Efficiency + Redundancy")
        try:
            # Efficiency computed inline; redundancy loaded from pickle files
            migrate_pickle_to_db(
                dataset_name=args.dataset, 
                model_name=args.model
            )
            logger.info("✓ Trace migration complete")
        except Exception as e:
            logger.error(f"✗ Trace migration failed: {e}")
            import traceback
            traceback.print_exc()
            sys.exit(1)
    
    # Migrate PU data
    if args.all or args.pu_only:
        print_banner("Migrating Pedagogical Utility Data")
        try:
            migrate_pu_data(dataset_name=args.dataset)
            logger.info("✓ PU migration complete")
        except Exception as e:
            logger.error(f"✗ PU migration failed: {e}")
            import traceback
            traceback.print_exc()
            sys.exit(1)

    # Migrate backtracking analysis data
    if args.all or args.backtracking_only:
        print_banner("Migrating Backtracking Analysis Data")
        try:
            migrate_backtracking_data(dataset_name=args.dataset, model_name=args.model)
            logger.info("✓ Backtracking migration complete")
        except Exception as e:
            logger.error(f"✗ Backtracking migration failed: {e}")
            import traceback
            traceback.print_exc()
            sys.exit(1)
    
    # teacher_score is filled during PU migration; no separate step is needed.
    
    # Rebuild cache
    if (args.all or args.pu_only or args.rebuild_cache) and not args.skip_cache:
        try:
            rebuild_cache(db, dataset_name=args.dataset, smoke_teachers=args.smoke_teachers)
            logger.info("✓ Cache rebuild complete")
        except Exception as e:
            logger.error(f"✗ Cache rebuild failed: {e}")
            import traceback
            traceback.print_exc()
            sys.exit(1)
    
    # Final stats
    print_banner("Migration Complete!")
    print_stats(db)
    
    db_size_mb = db_path.stat().st_size / 1024 / 1024
    elapsed = (datetime.now() - start_time).total_seconds()
    
    print(f"📁 Database: {db_path}")
    print(f"💾 Size: {db_size_mb:.1f} MB")
    print(f"⏱️  Time: {elapsed/60:.1f} minutes")
    print()
    print("🚀 Next steps:")
    print("   1. Start Flask server: python src/viz/app_db.py")
    print("   2. Visit: http://localhost:8080")
    print()
    
    db.close()


if __name__ == '__main__':
    main()

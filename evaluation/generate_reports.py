# ============================================================
# FILE: evaluation/generate_reports.py
# ============================================================

import sys
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import logging

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.logger import setup_logger

logger = logging.getLogger(__name__)


def generate_training_report(metrics_path='logs/dqn_metrics.json'):
    """Generate comprehensive training report"""
    import json
    
    logger.info("Generating training report...")
    
    # Load metrics
    with open(metrics_path, 'r') as f:
        metrics = json.load(f)
    
    episode_metrics = metrics['episode_metrics']
    eval_metrics = metrics['eval_metrics']
    
    # Create report
    fig, axes = plt.subplots(3, 2, figsize=(15, 12))
    fig.suptitle('Training Report', fontsize=16, fontweight='bold')
    
    # 1. Episode Rewards
    axes[0, 0].plot(episode_metrics['episode'], episode_metrics['reward'], alpha=0.6)
    
    # Moving average
    window = 50
    if len(episode_metrics['reward']) >= window:
        moving_avg = pd.Series(episode_metrics['reward']).rolling(window).mean()
        axes[0, 0].plot(episode_metrics['episode'], moving_avg, 
                       linewidth=2, label=f'Moving Avg ({window})')
    
    axes[0, 0].set_xlabel('Episode')
    axes[0, 0].set_ylabel('Reward')
    axes[0, 0].set_title('Training Rewards')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. Loss
    axes[0, 1].plot(episode_metrics['episode'], episode_metrics['loss'])
    axes[0, 1].set_xlabel('Episode')
    axes[0, 1].set_ylabel('Loss')
    axes[0, 1].set_title('Training Loss')
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. Response Times
    axes[1, 0].plot(episode_metrics['episode'], episode_metrics['avg_response_time'])
    axes[1, 0].set_xlabel('Episode')
    axes[1, 0].set_ylabel('Response Time (s)')
    axes[1, 0].set_title('Average Response Time')
    axes[1, 0].grid(True, alpha=0.3)
    
    # 4. Completed Dispatches
    axes[1, 1].plot(episode_metrics['episode'], episode_metrics['completed_dispatches'])
    axes[1, 1].set_xlabel('Episode')
    axes[1, 1].set_ylabel('Dispatches')
    axes[1, 1].set_title('Completed Dispatches per Episode')
    axes[1, 1].grid(True, alpha=0.3)
    
    # 5. Epsilon Decay (if DQN)
    if any(e > 0 for e in episode_metrics['epsilon']):
        axes[2, 0].plot(episode_metrics['episode'], episode_metrics['epsilon'])
        axes[2, 0].set_xlabel('Episode')
        axes[2, 0].set_ylabel('Epsilon')
        axes[2, 0].set_title('Exploration Rate (Epsilon)')
        axes[2, 0].grid(True, alpha=0.3)
    
    # 6. Evaluation Performance
    if eval_metrics and len(eval_metrics['episode']) > 0:
        axes[2, 1].plot(eval_metrics['episode'], eval_metrics['eval_reward'], 
                       marker='o', label='Eval Reward')
        axes[2, 1].set_xlabel('Episode')
        axes[2, 1].set_ylabel('Evaluation Reward')
        axes[2, 1].set_title('Evaluation Performance')
        axes[2, 1].legend()
        axes[2, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    report_path = 'logs/training_report.png'
    plt.savefig(report_path, dpi=300, bbox_inches='tight')
    logger.info(f"Training report saved to {report_path}")
    
    plt.close()


def generate_comparison_report(comparison_csv='logs/agent_comparison.csv'):
    """Generate agent comparison report"""
    logger.info("Generating comparison report...")
    
    # Load comparison data
    df = pd.read_csv(comparison_csv, index_col=0)
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('Agent Comparison Report', fontsize=16, fontweight='bold')
    
    # 1. Average Reward Comparison
    df['avg_reward'].plot(kind='bar', ax=axes[0, 0], color='skyblue')
    axes[0, 0].set_ylabel('Average Reward')
    axes[0, 0].set_title('Average Reward by Agent')
    axes[0, 0].grid(True, alpha=0.3, axis='y')
    axes[0, 0].tick_params(axis='x', rotation=45)
    
    # 2. Response Time Comparison
    df['avg_response_time'].plot(kind='bar', ax=axes[0, 1], color='lightcoral')
    axes[0, 1].set_ylabel('Response Time (s)')
    axes[0, 1].set_title('Average Response Time by Agent')
    axes[0, 1].grid(True, alpha=0.3, axis='y')
    axes[0, 1].tick_params(axis='x', rotation=45)
    
    # 3. Success Rate Comparison
    if 'avg_success_rate' in df.columns:
        df['avg_success_rate'].plot(kind='bar', ax=axes[1, 0], color='lightgreen')
        axes[1, 0].set_ylabel('Success Rate')
        axes[1, 0].set_title('Success Rate by Agent')
        axes[1, 0].grid(True, alpha=0.3, axis='y')
        axes[1, 0].tick_params(axis='x', rotation=45)
    
    # 4. Overall Score (composite metric)
    # Normalize metrics and create composite score
    normalized = df[['avg_reward', 'avg_response_time']].copy()
    normalized['avg_reward'] = (normalized['avg_reward'] - normalized['avg_reward'].min()) / \
                               (normalized['avg_reward'].max() - normalized['avg_reward'].min())
    normalized['avg_response_time'] = 1 - ((normalized['avg_response_time'] - normalized['avg_response_time'].min()) / \
                                           (normalized['avg_response_time'].max() - normalized['avg_response_time'].min()))
    
    composite_score = normalized.mean(axis=1)
    composite_score.plot(kind='bar', ax=axes[1, 1], color='gold')
    axes[1, 1].set_ylabel('Composite Score')
    axes[1, 1].set_title('Overall Performance Score')
    axes[1, 1].grid(True, alpha=0.3, axis='y')
    axes[1, 1].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    
    report_path = 'logs/comparison_report.png'
    plt.savefig(report_path, dpi=300, bbox_inches='tight')
    logger.info(f"Comparison report saved to {report_path}")
    
    plt.close()


def generate_summary_report():
    """Generate comprehensive summary report"""
    logger.info("Generating summary report...")
    
    report_lines = [
        "="*70,
        "AI AMBULANCE DISPATCH SYSTEM - SUMMARY REPORT",
        "="*70,
        ""
    ]
    
    # Try to load various metrics
    try:
        import json
        with open('logs/dqn_metrics.json', 'r') as f:
            metrics = json.load(f)
        
        final_reward = metrics['episode_metrics']['reward'][-1]
        final_response_time = metrics['episode_metrics']['avg_response_time'][-1]
        
        report_lines.extend([
            "TRAINING RESULTS:",
            f"  Final Episode Reward: {final_reward:.2f}",
            f"  Final Avg Response Time: {final_response_time:.2f}s",
            ""
        ])
    except:
        pass
    
    # Benchmark results
    try:
        df = pd.read_csv('logs/benchmark_results.csv', index_col=0)
        
        report_lines.extend([
            "BENCHMARK COMPARISON:",
            df.to_string(),
            ""
        ])
    except:
        pass
    
    report_lines.extend([
        "="*70,
        "Report generated successfully",
        "="*70
    ])
    
    report_text = "\n".join(report_lines)
    
    # Save to file
    with open('logs/summary_report.txt', 'w') as f:
        f.write(report_text)
    
    logger.info(report_text)
    logger.info("\nSummary report saved to logs/summary_report.txt")


if __name__ == '__main__':
    setup_logger('logs/reporting.log')
    
    # Generate all reports
    try:
        generate_training_report()
    except Exception as e:
        logger.error(f"Could not generate training report: {e}")
    
    try:
        generate_comparison_report()
    except Exception as e:
        logger.error(f"Could not generate comparison report: {e}")
    
    try:
        generate_summary_report()
    except Exception as e:
        logger.error(f"Could not generate summary report: {e}")

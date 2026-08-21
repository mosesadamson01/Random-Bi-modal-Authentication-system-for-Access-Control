import json
import csv
import os
from datetime import datetime
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# ============================================================================
# ACCURACY TRACKING AND LOGGING SYSTEM
# ============================================================================

class AccuracyTracker:
    """
    Comprehensive accuracy tracking system for all face recognition loss functions.
    
    Features:
    - Tracks metrics for all 7 loss functions
    - Saves to JSON, CSV, and Excel formats
    - Generates comparison plots
    - Computes statistics and rankings
    """
    
    def __init__(self, output_dir="./accuracy_logs"):
        """Initialize accuracy tracker."""
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Dictionary to store metrics for each loss function
        self.metrics = {
            "BCE": self._init_loss_metrics(),
            "Triplet": self._init_loss_metrics(),
            "Contrastive": self._init_loss_metrics(),
            "Euclidean": self._init_loss_metrics(),
            "Sigmoid": self._init_loss_metrics(),
            "Cosine": self._init_loss_metrics(),
            "ArcFace": self._init_loss_metrics()
        }
        
        self.loss_names = list(self.metrics.keys())
        self.session_name = f"training_session_{self.timestamp}"
    
    def _init_loss_metrics(self):
        """Initialize metrics dictionary for a loss function."""
        return {
            "epochs": [],
            "train_loss": [],
            "val_loss": [],
            "train_accuracy": [],
            "val_accuracy": [],
            "train_auc": [],
            "val_auc": [],
            "learning_rates": [],
            "convergence_epoch": None,
            "best_val_accuracy": 0.0,
            "best_val_loss": float('inf'),
            "total_training_time": 0.0
        }
    
    def log_epoch(self, loss_name, epoch, metrics_dict):
        """Log metrics for an epoch."""
        if loss_name not in self.metrics:
            raise ValueError(f"Unknown loss function: {loss_name}")
        
        m = self.metrics[loss_name]
        m["epochs"].append(epoch)
        m["train_loss"].append(metrics_dict.get("train_loss", 0.0))
        m["val_loss"].append(metrics_dict.get("val_loss", 0.0))
        m["train_accuracy"].append(metrics_dict.get("train_accuracy", 0.0))
        m["val_accuracy"].append(metrics_dict.get("val_accuracy", 0.0))
        m["train_auc"].append(metrics_dict.get("train_auc", 0.0))
        m["val_auc"].append(metrics_dict.get("val_auc", 0.0))
        m["learning_rates"].append(metrics_dict.get("learning_rate", 0.0))
        
        # Update best metrics
        if metrics_dict.get("val_accuracy", 0.0) > m["best_val_accuracy"]:
            m["best_val_accuracy"] = metrics_dict.get("val_accuracy", 0.0)
            m["convergence_epoch"] = epoch
        
        if metrics_dict.get("val_loss", float('inf')) < m["best_val_loss"]:
            m["best_val_loss"] = metrics_dict.get("val_loss", float('inf'))
    
    def set_training_time(self, loss_name, training_time):
        """Set total training time for a loss function."""
        if loss_name in self.metrics:
            self.metrics[loss_name]["total_training_time"] = training_time
    
    def save_to_json(self):
        """Save all metrics to JSON file."""
        json_file = self.output_dir / f"metrics_{self.timestamp}.json"
        
        with open(json_file, 'w') as f:
            json.dump(self.metrics, f, indent=4)
        
        print(f"✓ Metrics saved to: {json_file}")
        return json_file
    
    def save_to_csv(self):
        """Save metrics to CSV files (one per loss function)."""
        csv_files = []
        
        for loss_name, metrics in self.metrics.items():
            csv_file = self.output_dir / f"metrics_{loss_name}_{self.timestamp}.csv"
            
            data = {
                "Epoch": metrics["epochs"],
                "Train Loss": metrics["train_loss"],
                "Val Loss": metrics["val_loss"],
                "Train Accuracy": metrics["train_accuracy"],
                "Val Accuracy": metrics["val_accuracy"],
                "Train AUC": metrics["train_auc"],
                "Val AUC": metrics["val_auc"],
                "Learning Rate": metrics["learning_rates"]
            }
            
            df = pd.DataFrame(data)
            df.to_csv(csv_file, index=False)
            csv_files.append(csv_file)
            
            print(f"✓ CSV saved: {csv_file}")
        
        return csv_files
    
    def save_to_excel(self):
        """Save all metrics to a single Excel file with multiple sheets."""
        excel_file = self.output_dir / f"metrics_comparison_{self.timestamp}.xlsx"
        
        with pd.ExcelWriter(excel_file, engine='openpyxl') as writer:
            # Summary sheet
            summary_data = []
            for loss_name, metrics in self.metrics.items():
                if len(metrics["epochs"]) > 0:
                    summary_data.append({
                        "Loss Function": loss_name,
                        "Best Val Accuracy": f"{metrics['best_val_accuracy']:.4f}",
                        "Best Val Loss": f"{metrics['best_val_loss']:.4f}",
                        "Convergence Epoch": metrics["convergence_epoch"],
                        "Total Training Time (s)": f"{metrics['total_training_time']:.2f}",
                        "Num Epochs": len(metrics["epochs"])
                    })
            
            summary_df = pd.DataFrame(summary_data)
            summary_df.to_excel(writer, sheet_name="Summary", index=False)
            
            # Individual sheets for each loss function
            for loss_name, metrics in self.metrics.items():
                if len(metrics["epochs"]) > 0:
                    data = {
                        "Epoch": metrics["epochs"],
                        "Train Loss": metrics["train_loss"],
                        "Val Loss": metrics["val_loss"],
                        "Train Accuracy": metrics["train_accuracy"],
                        "Val Accuracy": metrics["val_accuracy"],
                        "Train AUC": metrics["train_auc"],
                        "Val AUC": metrics["val_auc"],
                        "Learning Rate": metrics["learning_rates"]
                    }
                    
                    df = pd.DataFrame(data)
                    df.to_excel(writer, sheet_name=loss_name, index=False)
        
        print(f"✓ Excel file saved: {excel_file}")
        return excel_file
    
    def generate_comparison_plots(self):
        """Generate comprehensive comparison plots."""
        plot_dir = self.output_dir / "plots" / self.timestamp
        plot_dir.mkdir(parents=True, exist_ok=True)
        
        # 1. Accuracy Comparison
        self._plot_accuracy_comparison(plot_dir)
        
        # 2. Loss Curves Comparison
        self._plot_loss_comparison(plot_dir)
        
        # 3. AUC Comparison
        self._plot_auc_comparison(plot_dir)
        
        # 4. Convergence Speed
        self._plot_convergence_speed(plot_dir)
        
        # 5. Training Time vs Accuracy
        self._plot_training_time_vs_accuracy(plot_dir)
        
        # 6. Learning Rate Schedules
        self._plot_learning_rates(plot_dir)
        
        print(f"✓ Plots saved to: {plot_dir}")
        return plot_dir
    
    def _plot_accuracy_comparison(self, plot_dir):
        """Plot validation accuracy for all loss functions."""
        plt.figure(figsize=(14, 8))
        
        for loss_name, metrics in self.metrics.items():
            if len(metrics["val_accuracy"]) > 0:
                plt.plot(metrics["epochs"], metrics["val_accuracy"], 
                        marker='o', linewidth=2, label=loss_name, alpha=0.8)
        
        plt.xlabel("Epoch", fontsize=12)
        plt.ylabel("Validation Accuracy", fontsize=12)
        plt.title("Validation Accuracy Comparison - All Loss Functions", fontsize=14, fontweight='bold')
        plt.legend(fontsize=11)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(plot_dir / "accuracy_comparison.png", dpi=300)
        plt.close()
    
    def _plot_loss_comparison(self, plot_dir):
        """Plot validation loss for all loss functions."""
        fig, axes = plt.subplots(2, 4, figsize=(18, 10))
        axes = axes.flatten()
        
        for idx, (loss_name, metrics) in enumerate(self.metrics.items()):
            if len(metrics["val_loss"]) > 0:
                ax = axes[idx]
                ax.plot(metrics["epochs"], metrics["train_loss"], 'b-o', label='Train Loss', alpha=0.7)
                ax.plot(metrics["epochs"], metrics["val_loss"], 'r-s', label='Val Loss', alpha=0.7)
                ax.set_xlabel("Epoch")
                ax.set_ylabel("Loss")
                ax.set_title(f"{loss_name} Loss Curves")
                ax.legend()
                ax.grid(True, alpha=0.3)
        
        # Hide empty subplot
        axes[-1].axis('off')
        
        plt.tight_layout()
        plt.savefig(plot_dir / "loss_comparison.png", dpi=300)
        plt.close()
    
    def _plot_auc_comparison(self, plot_dir):
        """Plot AUC comparison."""
        plt.figure(figsize=(14, 8))
        
        for loss_name, metrics in self.metrics.items():
            if len(metrics["val_auc"]) > 0:
                plt.plot(metrics["epochs"], metrics["val_auc"], 
                        marker='o', linewidth=2, label=loss_name, alpha=0.8)
        
        plt.xlabel("Epoch", fontsize=12)
        plt.ylabel("Validation AUC", fontsize=12)
        plt.title("Validation AUC Comparison - All Loss Functions", fontsize=14, fontweight='bold')
        plt.legend(fontsize=11)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(plot_dir / "auc_comparison.png", dpi=300)
        plt.close()
    
    def _plot_convergence_speed(self, plot_dir):
        """Plot convergence speed (epochs to 90% accuracy)."""
        convergence_epochs = []
        loss_names_with_data = []
        
        for loss_name, metrics in self.metrics.items():
            if len(metrics["val_accuracy"]) > 0:
                for epoch, acc in zip(metrics["epochs"], metrics["val_accuracy"]):
                    if acc >= 0.90:
                        convergence_epochs.append(epoch)
                        loss_names_with_data.append(loss_name)
                        break
                else:
                    convergence_epochs.append(len(metrics["epochs"]))
                    loss_names_with_data.append(loss_name)
        
        if convergence_epochs:
            colors = plt.cm.viridis(np.linspace(0, 1, len(convergence_epochs)))
            plt.figure(figsize=(12, 6))
            bars = plt.bar(loss_names_with_data, convergence_epochs, color=colors, edgecolor='black', linewidth=1.5)
            
            for bar in bars:
                height = bar.get_height()
                plt.text(bar.get_x() + bar.get_width()/2., height,
                        f'{int(height)}', ha='center', va='bottom', fontsize=11, fontweight='bold')
            
            plt.ylabel("Epochs to 90% Accuracy", fontsize=12)
            plt.title("Convergence Speed Comparison", fontsize=14, fontweight='bold')
            plt.grid(True, alpha=0.3, axis='y')
            plt.tight_layout()
            plt.savefig(plot_dir / "convergence_speed.png", dpi=300)
            plt.close()
    
    def _plot_training_time_vs_accuracy(self, plot_dir):
        """Plot training time vs final accuracy."""
        training_times = []
        accuracies = []
        names = []
        
        for loss_name, metrics in self.metrics.items():
            if metrics["best_val_accuracy"] > 0 and metrics["total_training_time"] > 0:
                training_times.append(metrics["total_training_time"])
                accuracies.append(metrics["best_val_accuracy"])
                names.append(loss_name)
        
        if training_times:
            plt.figure(figsize=(12, 7))
            colors = plt.cm.viridis(np.linspace(0, 1, len(names)))
            
            for i, (x, y, name) in enumerate(zip(training_times, accuracies, names)):
                plt.scatter(x, y, s=500, alpha=0.7, label=name, color=colors[i])
                plt.annotate(name, (x, y), fontsize=10, ha='center', va='center', fontweight='bold')
            
            plt.xlabel("Total Training Time (seconds)", fontsize=12)
            plt.ylabel("Best Validation Accuracy", fontsize=12)
            plt.title("Training Time vs Accuracy Trade-off", fontsize=14, fontweight='bold')
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(plot_dir / "training_time_vs_accuracy.png", dpi=300)
            plt.close()
    
    def _plot_learning_rates(self, plot_dir):
        """Plot learning rate schedules."""
        fig, axes = plt.subplots(2, 4, figsize=(18, 10))
        axes = axes.flatten()
        
        for idx, (loss_name, metrics) in enumerate(self.metrics.items()):
            if len(metrics["learning_rates"]) > 0:
                ax = axes[idx]
                ax.plot(metrics["epochs"], metrics["learning_rates"], 'b-o', linewidth=2)
                ax.set_xlabel("Epoch")
                ax.set_ylabel("Learning Rate")
                ax.set_title(f"{loss_name} LR Schedule")
                ax.grid(True, alpha=0.3)
                ax.set_yscale('log')
        
        axes[-1].axis('off')
        
        plt.tight_layout()
        plt.savefig(plot_dir / "learning_rates.png", dpi=300)
        plt.close()
    
    def generate_summary_report(self):
        """Generate comprehensive text summary report."""
        report_file = self.output_dir / f"summary_report_{self.timestamp}.txt"
        
        with open(report_file, 'w') as f:
            f.write("=" * 80 + "\n")
            f.write("FACE RECOGNITION LOSS FUNCTIONS - TRAINING SUMMARY REPORT\n")
            f.write("=" * 80 + "\n\n")
            
            f.write(f"Session: {self.session_name}\n")
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            # Overall Comparison Table
            f.write("-" * 80 + "\n")
            f.write("OVERALL COMPARISON\n")
            f.write("-" * 80 + "\n\n")
            
            f.write(f"{'Loss Function':<15} {'Best Acc':<12} {'Convergence':<15} {'Time (s)':<12} {'Epochs':<10}\n")
            f.write("-" * 80 + "\n")
            
            for loss_name in self.loss_names:
                metrics = self.metrics[loss_name]
                if len(metrics["epochs"]) > 0:
                    f.write(f"{loss_name:<15} {metrics['best_val_accuracy']:<12.4f} "
                           f"{metrics['convergence_epoch']:<15} "
                           f"{metrics['total_training_time']:<12.2f} "
                           f"{len(metrics['epochs']):<10}\n")
            
            f.write("\n")
            
            # Detailed Results
            f.write("-" * 80 + "\n")
            f.write("DETAILED RESULTS\n")
            f.write("-" * 80 + "\n\n")
            
            for loss_name in self.loss_names:
                metrics = self.metrics[loss_name]
                if len(metrics["epochs"]) > 0:
                    f.write(f"\n{loss_name.upper()}\n")
                    f.write("-" * 40 + "\n")
                    f.write(f"Best Validation Accuracy: {metrics['best_val_accuracy']:.4f}\n")
                    f.write(f"Best Validation Loss: {metrics['best_val_loss']:.6f}\n")
                    f.write(f"Convergence Epoch: {metrics['convergence_epoch']}\n")
                    f.write(f"Total Training Time: {metrics['total_training_time']:.2f} seconds\n")
                    f.write(f"Total Epochs: {len(metrics['epochs'])}\n")
                    
                    if metrics['val_auc']:
                        f.write(f"Final AUC: {metrics['val_auc'][-1]:.4f}\n")
            
            # Rankings
            f.write("\n\n" + "=" * 80 + "\n")
            f.write("RANKINGS\n")
            f.write("=" * 80 + "\n\n")
            
            # Accuracy ranking
            f.write("Accuracy Ranking:\n")
            sorted_by_acc = sorted(
                [(n, self.metrics[n]['best_val_accuracy']) for n in self.loss_names 
                 if len(self.metrics[n]['epochs']) > 0],
                key=lambda x: x[1],
                reverse=True
            )
            for rank, (name, acc) in enumerate(sorted_by_acc, 1):
                f.write(f"  {rank}. {name}: {acc:.4f}\n")
            
            # Speed ranking
            f.write("\nConvergence Speed Ranking (lower is better):\n")
            sorted_by_speed = sorted(
                [(n, self.metrics[n]['convergence_epoch']) for n in self.loss_names 
                 if self.metrics[n]['convergence_epoch'] is not None],
                key=lambda x: x[1] if x[1] is not None else float('inf')
            )
            for rank, (name, epoch) in enumerate(sorted_by_speed, 1):
                f.write(f"  {rank}. {name}: {epoch} epochs\n")
            
            # Efficiency ranking
            f.write("\nEfficiency Ranking (Accuracy per Second):\n")
            efficiency = []
            for name in self.loss_names:
                metrics = self.metrics[name]
                if metrics['total_training_time'] > 0:
                    eff = metrics['best_val_accuracy'] / (metrics['total_training_time'] / 3600)
                    efficiency.append((name, eff))
            
            sorted_by_eff = sorted(efficiency, key=lambda x: x[1], reverse=True)
            for rank, (name, eff) in enumerate(sorted_by_eff, 1):
                f.write(f"  {rank}. {name}: {eff:.2f} accuracy/hour\n")
        
        print(f"✓ Summary report saved: {report_file}")
        return report_file
    
    def get_best_loss_function(self, metric='accuracy'):
        """Get the best performing loss function."""
        if metric == 'accuracy':
            best_name = max(
                [(n, self.metrics[n]['best_val_accuracy']) for n in self.loss_names],
                key=lambda x: x[1]
            )
            return best_name[0], best_name[1]
        
        elif metric == 'convergence':
            convergence_data = [(n, self.metrics[n]['convergence_epoch']) 
                               for n in self.loss_names 
                               if self.metrics[n]['convergence_epoch'] is not None]
            best_name = min(convergence_data, key=lambda x: x[1])
            return best_name[0], best_name[1]
        
        elif metric == 'efficiency':
            efficiency = []
            for name in self.loss_names:
                m = self.metrics[name]
                if m['total_training_time'] > 0:
                    eff = m['best_val_accuracy'] / (m['total_training_time'] / 3600)
                    efficiency.append((name, eff))
            best_name = max(efficiency, key=lambda x: x[1])
            return best_name[0], best_name[1]
    
    def print_summary(self):
        """Print summary to console."""
        print("\n" + "=" * 80)
        print("FACE RECOGNITION LOSS FUNCTIONS - SUMMARY")
        print("=" * 80 + "\n")
        
        print(f"{'Loss Function':<15} {'Best Acc':<12} {'Convergence':<15} {'Time (s)':<12}")
        print("-" * 80)
        
        for loss_name in self.loss_names:
            metrics = self.metrics[loss_name]
            if len(metrics["epochs"]) > 0:
                print(f"{loss_name:<15} {metrics['best_val_accuracy']:<12.4f} "
                      f"{metrics['convergence_epoch']:<15} {metrics['total_training_time']:<12.2f}")
        
        print("\n" + "=" * 80)
        
        # Best performers
        best_acc, acc_value = self.get_best_loss_function('accuracy')
        best_conv, conv_value = self.get_best_loss_function('convergence')
        best_eff, eff_value = self.get_best_loss_function('efficiency')
        
        print(f"\n✓ Best Accuracy: {best_acc} ({acc_value:.4f})")
        print(f"✓ Fastest Convergence: {best_conv} ({conv_value} epochs)")
        print(f"✓ Most Efficient: {best_eff} ({eff_value:.2f} accuracy/hour)")
        print("\n" + "=" * 80 + "\n")


if __name__ == "__main__":
    tracker = AccuracyTracker()
    print("✓ Accuracy tracker initialized successfully")
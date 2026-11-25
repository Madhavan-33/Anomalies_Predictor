import os
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime, timedelta

# Avoid permission warning on matplotlib cache
os.environ['MPLCONFIGDIR'] = os.path.join(os.getcwd(), '.matplotlib_cache')

def generate_gantt_chart(output_filename="gantt_chart_third_review.png"):
    # Define tasks, start dates, end dates, durations, and colors
    # Matches Figure 7.1 from Second Review Report, plus the 4 new modules up to Nov 10
    tasks = [
        # --- Prior Work (July to September 22) ---
        {
            "name": "TinyML & STM32 Domain Study",
            "start": "2026-07-08",
            "end": "2026-07-18",
            "duration": "10d",
            "color": "#d9534f"  # Red / Coral
        },
        {
            "name": "System Initialization & Setup",
            "start": "2026-07-18",
            "end": "2026-07-26",
            "duration": "8d",
            "color": "#d9534f"
        },
        {
            "name": "Sensor Data Ingestion & Preprocessing",
            "start": "2026-07-26",
            "end": "2026-08-06",
            "duration": "11d",
            "color": "#d9534f"
        },
        {
            "name": "Baseline Anomaly Model Development",
            "start": "2026-08-06",
            "end": "2026-08-17",
            "duration": "11d",
            "color": "#d9534f"
        },
        {
            "name": "Multi-Method Thresholding & Selection",
            "start": "2026-08-17",
            "end": "2026-08-26",
            "duration": "9d",
            "color": "#d9534f"
        },
        {
            "name": "Multi-Task Neural Network Design",
            "start": "2026-08-26",
            "end": "2026-09-03",
            "duration": "8d",
            "color": "#4285f4"  # Blue
        },
        {
            "name": "TinyML Quantization & C Export Engine",
            "start": "2026-09-03",
            "end": "2026-09-09",
            "duration": "6d",
            "color": "#00bcd4"  # Cyan
        },
        {
            "name": "Renode MCU Emulation & Firmware Setup",
            "start": "2026-09-09",
            "end": "2026-09-17",
            "duration": "8d",
            "color": "#26a69a"  # Teal / Green
        },
        {
            "name": "Streamlit Diagnostic Dashboard",
            "start": "2026-09-15",
            "end": "2026-09-23",
            "duration": "8d",
            "color": "#f57c00"  # Amber / Orange
        },
        {
            "name": "System Integration & Mentor Submission",
            "start": "2026-09-16",
            "end": "2026-09-23",
            "duration": "7d",
            "color": "#e06666"  # Coral
        },

        # --- Added Work Done: Sept 22 to Nov 10 (Divided into 4 Distinct Modules) ---
        {
            "name": "Cloud Deployment & Web Service (Render/Vercel)",
            "start": "2026-09-23",
            "end": "2026-10-06",
            "duration": "13d",
            "color": "#8e44ad"  # Purple / Indigo
        },
        {
            "name": "Tactile Mesh Telemetry & Retraining Pipeline",
            "start": "2026-10-06",
            "end": "2026-10-20",
            "duration": "14d",
            "color": "#009688"  # Teal
        },
        {
            "name": "Advanced 9-Sensor UI & Waveform Profiler",
            "start": "2026-10-20",
            "end": "2026-10-31",
            "duration": "11d",
            "color": "#e67e22"  # Vivid Orange
        },
        {
            "name": "HIL Latency Profiling & Review 3 Validation",
            "start": "2026-10-31",
            "end": "2026-11-10",
            "duration": "10d",
            "color": "#c0392b"  # Deep Crimson
        }
    ]

    # Convert date strings to datetime objects
    for t in tasks:
        t["start_dt"] = datetime.strptime(t["start"], "%Y-%m-%d")
        t["end_dt"] = datetime.strptime(t["end"], "%Y-%m-%d")
        t["days"] = (t["end_dt"] - t["start_dt"]).days

    # Plot setup
    fig, ax = plt.subplots(figsize=(13.5, 7.8), dpi=300)
    fig.patch.set_facecolor('white')
    ax.set_facecolor('white')

    y_pos = list(range(len(tasks)))
    bar_height = 0.58

    # Draw horizontal bars
    for i, t in enumerate(tasks):
        start_num = mdates.date2num(t["start_dt"])
        end_num = mdates.date2num(t["end_dt"])
        width = end_num - start_num

        ax.barh(
            y=i,
            width=width,
            left=start_num,
            height=bar_height,
            color=t["color"],
            edgecolor='#333333',
            linewidth=0.8,
            alpha=0.9
        )

        # Centered duration text inside bar
        mid_x = start_num + width / 2.0
        ax.text(
            mid_x, i, t["duration"],
            ha='center', va='center',
            color='white',
            fontweight='bold',
            fontsize=8.5,
            family='sans-serif'
        )

    # Invert Y-axis so earliest task is at the top
    ax.invert_yaxis()

    # Configure Y-axis
    task_labels = [t["name"] for t in tasks]
    ax.set_yticks(y_pos)
    ax.set_yticklabels(task_labels, fontsize=9.2, fontweight='bold', family='sans-serif', color='#111111')

    # Configure X-axis with weekly ticks matching Figure 7.1 style
    start_timeline = datetime(2026, 7, 7)
    end_timeline = datetime(2026, 11, 13)
    ax.set_xlim(mdates.date2num(start_timeline), mdates.date2num(end_timeline))

    # Weekly ticks on Tuesdays/Wednesdays (like 07-Jul, 14-Jul, 21-Jul, ..., 10-Nov)
    curr_date = start_timeline
    tick_dates = []
    while curr_date <= end_timeline:
        tick_dates.append(curr_date)
        curr_date += timedelta(days=7)

    ax.set_xticks([mdates.date2num(d) for d in tick_dates])
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%d-%b'))

    # Style X-axis ticks
    plt.xticks(fontsize=8.5, family='sans-serif', color='#222222')

    # Grid lines - vertical dotted lines for dates, no horizontal lines
    ax.xaxis.grid(True, linestyle=':', alpha=0.7, color='#b0b0b0', linewidth=0.8)
    ax.yaxis.grid(False)

    # Spines (borders)
    for spine in ['top', 'bottom', 'left', 'right']:
        ax.spines[spine].set_color('#333333')
        ax.spines[spine].set_linewidth(1.0)

    # Title and Labels
    ax.set_title("Work Plan Timeline (08-07-2026 to 10-11-2026)", fontsize=11.5, fontweight='bold', pad=14, color='#111111')
    ax.set_xlabel("Timeline", fontsize=9.5, labelpad=8, color='#111111')

    # Optimize margins
    plt.tight_layout()

    # Save output image
    plt.savefig(output_filename, dpi=300, bbox_inches='tight')
    print(f"Gantt chart saved successfully to {output_filename}")
    plt.close()

if __name__ == "__main__":
    generate_gantt_chart()


"""Monthly retraining schedule for the MMM pipeline.

serve() registers the flow as a deployment named monthly-retrain with
a cron schedule (1st of each month, 02:00) and keeps this process
running to execute it when triggered. In production this process
must live on an always-on machine; in Codespace it is a config demo.
"""

from pipeline import mmm_pipeline

if __name__ == "__main__":
    mmm_pipeline.serve(
        name="monthly-retrain",
        cron="0 2 1 * *",
    )

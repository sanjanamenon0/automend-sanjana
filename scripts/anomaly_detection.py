"""
Anomaly Detection - Flag suspicious sequences from Format A output
Sends email alert for critical anomalies
"""
import json
import logging
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from collections import Counter

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("logs/anomaly.log", mode="a")
    ]
)
log = logging.getLogger(__name__)

INPUT_PATH = "data/processed/format_a_sequences.json"

LABEL_NAMES = {
    0: "Normal",
    1: "Resource_Exhaustion",
    2: "System_Crash",
    3: "Network_Failure",
    4: "Data_Drift"
}

# ── Email config ──────────────────────────────────────────────────────────────
SENDER_EMAIL       = "sanjanatmenon@gmail.com"
RECEIVER_EMAIL     = "sanjanatmenon@gmail.com"
GMAIL_APP_PASSWORD = "xpge emda tzxu mvza"


def detect_anomalies(path=INPUT_PATH):
    log.info(f"Running anomaly detection on {path}")

    with open(path, "r") as f:
        sequences = json.load(f)

    anomalies = []
    for i, seq in enumerate(sequences):
        label = seq["label"]
        if label != 0:
            anomalies.append({
                "index":       i,
                "label":       label,
                "label_name":  LABEL_NAMES[label],
                "sequence_ids": seq["sequence_ids"]
            })

    log.warning(f"ALERT: {len(anomalies)} anomalies detected out of {len(sequences)} sequences")
    dist = Counter([a["label_name"] for a in anomalies])
    for name, count in dist.items():
        log.warning(f"  {name}: {count}")

    return anomalies


def send_alert(anomalies):
    critical = [a for a in anomalies if a["label"] in [1, 2]]

    if len(critical) > 0:
        log.critical("=" * 60)
        log.critical(f"CRITICAL: {len(critical)} Resource_Exhaustion/System_Crash detected!")
        log.critical("Action required: AutoMend Trigger Engine should initiate remediation")
        log.critical("=" * 60)

        subject = f"[AutoMend ALERT] {len(critical)} critical anomalies detected"
        body = f"""
AutoMend Pipeline Alert
=======================
CRITICAL anomalies detected in Alibaba 2017 Cluster Trace pipeline.

Critical Anomalies: {len(critical)}
Full breakdown:
{dict(Counter([a['label_name'] for a in anomalies]))}

Action Required:
- Resource_Exhaustion: Scale up memory/CPU limits
- System_Crash: Rollback or restart affected jobs
- AutoMend Trigger Engine should initiate remediation workflow
        """

        try:
            msg = MIMEMultipart()
            msg["From"]    = SENDER_EMAIL
            msg["To"]      = RECEIVER_EMAIL
            msg["Subject"] = subject
            msg.attach(MIMEText(body, "plain"))

            with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
                server.login(SENDER_EMAIL, GMAIL_APP_PASSWORD)
                server.sendmail(SENDER_EMAIL, RECEIVER_EMAIL, msg.as_string())

            log.info(f"Alert email sent to {RECEIVER_EMAIL}")
        except Exception as e:
            log.error(f"Failed to send email: {e}")
    else:
        log.info("No critical anomalies — no alert sent")


if __name__ == "__main__":
    anomalies = detect_anomalies()
    send_alert(anomalies)
    print(f"\nAnomalies detected: {len(anomalies)}")
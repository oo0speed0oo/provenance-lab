#!/usr/bin/env bash
# Start/stop Provenance Lab on the AI box. Usage: ./box.sh start|stop|restart|status|log
DIR="$(cd "$(dirname "$0")" && pwd)"
HOST="${PLAB_HOST:-$(tailscale ip -4 2>/dev/null | head -n1)}"
HOST="${HOST:-100.101.211.49}"
PORT="${PLAB_PORT:-8000}"
LOG="$HOME/plab.log"
PIDF="$HOME/plab.pid"
running() { [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; }
case "$1" in
  start)
    if running; then echo "Already running: http://$HOST:$PORT"; exit 0; fi
    [ -x "$DIR/.venv/bin/plab" ] || { echo "Setup missing: $DIR/.venv/bin/plab not found"; exit 1; }
    nohup "$DIR/.venv/bin/plab" --power serve --host "$HOST" --port "$PORT" > "$LOG" 2>&1 &
    echo $! > "$PIDF"; sleep 3
    if running; then echo "Started: http://$HOST:$PORT"; else echo "Failed to start. Last log lines:"; tail -n 15 "$LOG"; exit 1; fi ;;
  stop)
    if running; then kill "$(cat "$PIDF")"; rm -f "$PIDF"; echo "Stopped."; else pkill -f "plab --power" && echo "Stopped (old copy)." || echo "Not running."; rm -f "$PIDF"; fi ;;
  restart) "$0" stop; sleep 1; "$0" start ;;
  status) if running; then echo "Running: http://$HOST:$PORT"; else pgrep -f "plab --power" >/dev/null && echo "Running (started the old way)" || echo "Not running"; fi ;;
  log) tail -n 30 "$LOG" ;;
  *) echo "Use: ./box.sh start | stop | restart | status | log" ;;
esac

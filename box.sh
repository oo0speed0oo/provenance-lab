#!/usr/bin/env bash
# Start/stop Provenance Lab on the AI box.
# Usage: ./box.sh start|stop|restart|status|log
#        ./box.sh watch-start|watch-stop|watch-status   (auto-check files dropped in ~/plab-inbox)
DIR="$(cd "$(dirname "$0")" && pwd)"
HOST="${PLAB_HOST:-$(tailscale ip -4 2>/dev/null | head -n1)}"
HOST="${HOST:-100.101.211.49}"
PORT="${PLAB_PORT:-8000}"
LOG="$HOME/plab.log"
PIDF="$HOME/plab.pid"
INBOX="${PLAB_INBOX:-$HOME/plab-inbox}"
WLOG="$HOME/plab-watch.log"
WPID="$HOME/plab-watch.pid"
wrunning() { [ -f "$WPID" ] && kill -0 "$(cat "$WPID")" 2>/dev/null; }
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
  watch-start)
    if wrunning; then echo "Inbox watcher already running on $INBOX"; exit 0; fi
    [ -x "$DIR/.venv/bin/plab" ] || { echo "Setup missing: $DIR/.venv/bin/plab not found"; exit 1; }
    mkdir -p "$INBOX"
    nohup "$DIR/.venv/bin/plab" --power watch "$INBOX" --move-done > "$WLOG" 2>&1 &
    echo $! > "$WPID"; sleep 2
    if wrunning; then echo "Watching $INBOX. Put photos or videos in it; checked files move to $INBOX/checked."; else echo "Failed to start:"; tail -n 10 "$WLOG"; exit 1; fi ;;
  watch-stop) if wrunning; then kill "$(cat "$WPID")"; rm -f "$WPID"; echo "Inbox watcher stopped."; else echo "Inbox watcher is not running."; fi ;;
  watch-status) if wrunning; then echo "Inbox watcher running on $INBOX"; tail -n 5 "$WLOG"; else echo "Inbox watcher not running"; fi ;;
  *) echo "Use: ./box.sh start | stop | restart | status | log | watch-start | watch-stop | watch-status" ;;
esac

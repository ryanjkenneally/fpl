"""Start FPL Autopilot.

    python run.py                      open the website
    python run.py --simulate 2025-26   simulate one season in the terminal instead
"""
import argparse
import sys
import threading
import webbrowser


def main():
    p = argparse.ArgumentParser(description="A statistics-only Fantasy Premier League manager.")
    p.add_argument("--port", type=int, default=5050)
    p.add_argument("--no-browser", action="store_true", help="do not open a browser window")
    p.add_argument("--simulate", metavar="SEASON", help="run one season in the terminal and stop")
    p.add_argument("--fresh", action="store_true",
                   help="with --simulate: decide every past week again and redownload live data")
    a = p.parse_args()

    from fpl import data, web
    if a.simulate:
        if a.simulate not in web.SEASONS:
            sys.exit(f"Choose one of: {', '.join(web.SEASONS)}")
        try:
            r = web.run_season(a.simulate, fresh=a.fresh)
        except data.DataError as e:
            sys.exit(str(e))
        print(f"\n{r['real_total']:.0f} points from finished gameweeks"
              + (f" (average manager: {r['average_total']:.0f})" if r["average_total"] else ""))
        return
    web.start_job(data.LIVE_SEASON)      # bring the live season up to date
    url = f"http://localhost:{a.port}"
    print(f"FPL Autopilot is running at {url}  (press Ctrl+C to stop)")
    if not a.no_browser:
        threading.Timer(1.0, webbrowser.open, [url]).start()
    web.app.run(host="127.0.0.1", port=a.port, debug=False)


if __name__ == "__main__":
    main()

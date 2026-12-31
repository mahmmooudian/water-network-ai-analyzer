"""Launch the local dashboard. No remote listener or device connection."""
import argparse
import threading
import webbrowser
import uvicorn
def main():
    parser=argparse.ArgumentParser(description="Local Water Network AI Analyzer monitoring workbench")
    parser.add_argument("--port",type=int,default=8080)
    parser.add_argument("--open",action="store_true",help="Open the local dashboard in your browser.")
    args=parser.parse_args()
    if not 1024<=args.port<=65535:parser.error("Use a local port between 1024 and 65535.")
    print(f"Open http://127.0.0.1:{args.port} for offline synthetic monitoring.")
    if args.open:
        threading.Timer(1,lambda:webbrowser.open(f"http://127.0.0.1:{args.port}")).start()
    uvicorn.run("water_network_ai.webapp.api:app",host="127.0.0.1",port=args.port,log_level="warning")
if __name__=="__main__":main()

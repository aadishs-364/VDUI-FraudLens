"""Wait for the server to be ready before opening a browser."""
import threading
import time
import urllib.request
import webbrowser
import uvicorn

def open_when_ready():
    for _ in range(60):
        try:
            with urllib.request.urlopen('http://127.0.0.1:8765/api/meta',timeout=2) as r:
                if r.status==200:
                    webbrowser.open('http://127.0.0.1:8765')
                    return
        except OSError:
            time.sleep(.5)

if __name__=='__main__':
    try:
        with urllib.request.urlopen('http://127.0.0.1:8765/api/meta',timeout=2) as response:
            if response.status==200:
                webbrowser.open('http://127.0.0.1:8765')
                raise SystemExit(0)
    except OSError:
        pass
    threading.Thread(target=open_when_ready,daemon=True).start()
    uvicorn.run('server:app',host='127.0.0.1',port=8765)

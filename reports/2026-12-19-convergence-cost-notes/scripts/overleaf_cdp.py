"""Minimal CDP helper for the logged-in Overleaf Chrome (port 9333). Usage:
  ol.py new <zip>                 -> create a project from a zip, print its id
  ol.py compile <project_id>      -> compile, print status
"""
import asyncio, base64, json, sys, urllib.request
import websockets

PORT = 9333


async def page(url):
    ver = json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/json/version"))
    b = await websockets.connect(ver["webSocketDebuggerUrl"], max_size=None)
    await b.send(json.dumps({"id": 1, "method": "Target.createTarget", "params": {"url": url, "background": True}}))
    while True:
        m = json.loads(await b.recv())
        if m.get("id") == 1:
            tid = m["result"]["targetId"]
            break
    ws = await websockets.connect(f"ws://127.0.0.1:{PORT}/devtools/page/{tid}", max_size=None)
    return b, ws, tid


async def ev(ws, expr, i=[10]):
    i[0] += 1
    n = i[0]
    await ws.send(json.dumps({"id": n, "method": "Runtime.evaluate",
                              "params": {"expression": expr, "awaitPromise": True, "returnByValue": True}}))
    while True:
        m = json.loads(await ws.recv())
        if m.get("id") == n:
            r = m["result"]
            if "exceptionDetails" in r:
                raise RuntimeError(json.dumps(r["exceptionDetails"])[:800])
            return r["result"].get("value")


async def close(b, ws, tid):
    await ws.close()
    await b.send(json.dumps({"id": 2, "method": "Target.closeTarget", "params": {"targetId": tid}}))
    await b.close()


async def ready(ws):
    for _ in range(60):
        if await ev(ws, "document.readyState") == "complete" and await ev(
                ws, "!!document.querySelector('meta[name=ol-csrfToken]')"):
            return
        await asyncio.sleep(0.5)
    raise RuntimeError("page not ready / not logged in: " + str(await ev(ws, "location.href")))


async def new(zip_path):
    b, ws, tid = await page("https://www.overleaf.com/project")
    try:
        await ready(ws)
        data = base64.b64encode(open(zip_path, "rb").read()).decode()
        name = zip_path.split("/")[-1]
        js = """(async () => {
          const tok = document.querySelector('meta[name=ol-csrfToken]').content;
          const bin = Uint8Array.from(atob(%s), c => c.charCodeAt(0));
          const fd = new FormData();
          fd.append('name', %s);
          fd.append('qqfile', new File([bin], %s, {type: 'application/zip'}));
          const r = await fetch('/project/new/upload', {method: 'POST', headers: {'X-Csrf-Token': tok}, body: fd});
          return JSON.stringify({status: r.status, body: (await r.text()).slice(0, 400)});
        })()""" % (json.dumps(data), json.dumps(name), json.dumps(name))
        print(await ev(ws, js))
    finally:
        await close(b, ws, tid)


async def compile_(pid):
    b, ws, tid = await page("https://www.overleaf.com/project")
    try:
        await ready(ws)
        js = """(async () => {
          const tok = document.querySelector('meta[name=ol-csrfToken]').content;
          const r = await fetch('/project/%s/compile?auto_compile=false', {method: 'POST',
            headers: {'X-Csrf-Token': tok, 'Content-Type': 'application/json'},
            body: JSON.stringify({rootDoc_id: null, draft: false, check: 'silent', incrementalCompilesEnabled: false})});
          const j = await r.json();
          return JSON.stringify({http: r.status, status: j.status, files: (j.outputFiles || []).map(f => f.path).slice(0, 6)});
        })()""" % pid
        print(await ev(ws, js))
    finally:
        await close(b, ws, tid)

if __name__ == "__main__" and sys.argv[1] in ("new", "compile"):
    asyncio.run({"new": new, "compile": compile_}[sys.argv[1]](sys.argv[2]))


async def pull(pid, out):
    b, ws, tid = await page("https://www.overleaf.com/project")
    try:
        await ready(ws)
        js = """(async () => {
          const r = await fetch('/project/%s/download/zip');
          const buf = new Uint8Array(await r.arrayBuffer());
          let s = ''; for (let i = 0; i < buf.length; i += 32768) s += String.fromCharCode.apply(null, buf.subarray(i, i + 32768));
          return JSON.stringify({status: r.status, b64: btoa(s)});
        })()""" % pid
        j = json.loads(await ev(ws, js))
        open(out, "wb").write(base64.b64decode(j["b64"]))
        print(j["status"], out)
    finally:
        await close(b, ws, tid)


async def root(pid):
    """Print the project's root folder id, read from the editor's store."""
    b, ws, tid = await page(f"https://www.overleaf.com/project/{pid}")
    try:
        for _ in range(80):
            v = await ev(ws, """(() => { try { const p = window.overleaf.unstable.store.get('project');
                return p && p.rootFolder && p.rootFolder[0] ? p.rootFolder[0]._id : null } catch (e) { return null } })()""")
            if v:
                print(v)
                return v
            await asyncio.sleep(0.5)
        print("NOT FOUND")
    finally:
        await close(b, ws, tid)


async def put(pid, folder, manifest):
    """manifest: JSON file mapping remote relative path -> local path. Uploads each into the root folder."""
    files = json.load(open(manifest))
    b, ws, tid = await page("https://www.overleaf.com/project")
    try:
        await ready(ws)
        for rel, local in files.items():
            data = base64.b64encode(open(local, "rb").read()).decode()
            name = rel.split("/")[-1]
            js = """(async () => {
              const tok = document.querySelector('meta[name=ol-csrfToken]').content;
              const bin = Uint8Array.from(atob(%s), c => c.charCodeAt(0));
              const fd = new FormData();
              fd.append('relativePath', %s);
              fd.append('name', %s);
              fd.append('type', 'application/octet-stream');
              fd.append('qqfile', new File([bin], %s));
              const r = await fetch('/project/%s/upload?folder_id=%s', {method: 'POST', headers: {'X-Csrf-Token': tok}, body: fd});
              return r.status + ' ' + (await r.text()).slice(0, 160);
            })()""" % (json.dumps(data), json.dumps(rel if "/" in rel else None), json.dumps(name), json.dumps(name), pid, folder)
            print(rel, "->", await ev(ws, js))
    finally:
        await close(b, ws, tid)

if __name__ == "__main__" and sys.argv[1] in ("pull", "root", "put"):
    asyncio.run({"pull": pull, "root": root, "put": put}[sys.argv[1]](*sys.argv[2:]))

// Static site transport. A browser worker runs the same offline Python code as make offline.
(() => {
  let worker, seq = 0;
  const pending = new Map();
  function reset(message) {
    worker?.terminate();
    worker = undefined;
    for (const {reject, timer} of pending.values()) {
      clearTimeout(timer);
      reject(new Error(message));
    }
    pending.clear();
    window.codecBrowser.loading = true;
  }
  function start() {
    worker = new Worker("./worker.js");
    worker.onmessage = ({data}) => {
      if (data.failed) {
        console.warn(data.failed);
        reset("Couldn't load the local model. Check that jsDelivr is reachable, then retry.");
        return;
      }
      window.codecBrowser.loading = false;
      const job = pending.get(data.id);
      if (!job) return;
      pending.delete(data.id);
      clearTimeout(job.timer);
      if (data.error) job.reject(new Error(data.error));
      else job.resolve(data.result);
    };
    worker.onerror = () => reset("Couldn't start the browser worker. Reload the page or use make offline.");
  }
  window.codecBrowser = async (path, body) => {
    if (path === "/info") {
      const res = await fetch("./info.json");
      if (!res.ok) throw new Error("Couldn't load the examples and results.");
      return res.json();
    }
    if (path !== "/infer") throw new Error("The public page only supports local inference.");
    if (!worker) start();
    return new Promise((resolve, reject) => {
      const id = ++seq;
      const timer = setTimeout(() => reset("The model timed out. Retry to restart it."), 120000);
      pending.set(id, {resolve, reject, timer});
      worker.postMessage({id, body});
    });
  };
  window.codecBrowser.loading = true;
})();

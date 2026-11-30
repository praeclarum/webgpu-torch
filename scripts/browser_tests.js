// Runs web/tests/index.html in headless Chrome on WebGPU and exits nonzero if any test fails.
// Build the bundle first: `npx webpack --config webpack.config.tests.js`.
//
//   node scripts/browser_tests.js             # hardware adapter; fails if only a fallback adapter exists
//   node scripts/browser_tests.js --software  # SwiftShader software adapter (CI without a GPU)

const http = require("http");
const fs = require("fs");
const path = require("path");
const { chromium } = require("playwright-core");

const software = process.argv.includes("--software");
const timeoutMs = 20 * 60 * 1000;
const webRoot = path.resolve(__dirname, "..", "web");
const mimeTypes = {
    ".html": "text/html",
    ".js": "text/javascript",
    ".css": "text/css",
    ".json": "application/json",
    ".svg": "image/svg+xml",
};

function serve() {
    const server = http.createServer((req, res) => {
        const urlPath = decodeURIComponent(new URL(req.url, "http://x").pathname);
        const filePath = path.join(webRoot, urlPath);
        if (!filePath.startsWith(webRoot)) {
            res.writeHead(403).end();
            return;
        }
        fs.readFile(filePath, (err, data) => {
            if (err) {
                res.writeHead(404).end();
                return;
            }
            const type = mimeTypes[path.extname(filePath)] ?? "application/octet-stream";
            res.writeHead(200, { "Content-Type": type }).end(data);
        });
    });
    return new Promise((resolve) => server.listen(0, "127.0.0.1", () => resolve(server)));
}

function chromeArgs() {
    const args = ["--enable-unsafe-webgpu"];
    if (software) {
        args.push(
            "--use-webgpu-adapter=swiftshader",
            "--enable-unsafe-swiftshader",
            "--use-angle=swiftshader",
            "--enable-features=Vulkan",
            "--use-vulkan=swiftshader"
        );
    } else {
        args.push("--enable-gpu", "--ignore-gpu-blocklist");
        if (process.platform === "darwin") args.push("--use-angle=metal");
        if (process.platform === "linux") args.push("--enable-features=Vulkan");
    }
    return args;
}

async function main() {
    if (!fs.existsSync(path.join(webRoot, "tests", "tests.js"))) {
        throw new Error("web/tests/tests.js is missing; run `npx webpack --config webpack.config.tests.js`");
    }
    const server = await serve();
    const browser = await chromium.launch({
        channel: process.env.CHROME_CHANNEL ?? "chrome",
        headless: true,
        args: chromeArgs(),
    });
    try {
        const page = await browser.newPage();
        page.on("pageerror", (e) => console.error("[pageerror]", e.message));
        await page.goto(`http://127.0.0.1:${server.address().port}/tests/index.html`);

        const adapter = await page.evaluate(async () => {
            if (!navigator.gpu) return null;
            const a = await navigator.gpu.requestAdapter();
            if (!a) return null;
            const info = a.info ?? {};
            return {
                vendor: info.vendor,
                architecture: info.architecture,
                description: info.description,
                isFallbackAdapter: a.isFallbackAdapter ?? info.isFallbackAdapter ?? false,
            };
        });
        if (!adapter) throw new Error("No WebGPU adapter is available");
        const isSoftware =
            adapter.isFallbackAdapter || /swiftshader/i.test(`${adapter.vendor} ${adapter.architecture} ${adapter.description}`);
        console.log(
            `WebGPU adapter: ${adapter.vendor} / ${adapter.architecture} / ${adapter.description}` +
                (isSoftware ? " (software)" : " (hardware)")
        );
        if (!software && isSoftware) {
            throw new Error("Expected a hardware adapter but got a software one; pass --software to allow it");
        }

        const runError = await page.evaluate(
            (ms) =>
                Promise.race([
                    window.testRunPromise.then(() => null, (e) => String(e?.message ?? e)),
                    new Promise((resolve) => setTimeout(() => resolve(`Timed out after ${ms} ms`), ms)),
                ]),
            timeoutMs
        );
        const results = await page.evaluate(() => ({
            passed: document.querySelectorAll("tr.success").length,
            failures: [...document.querySelectorAll("tr.error")].map((row) => {
                const [name, error] = row.querySelectorAll("td");
                return `${name.textContent}: ${error.firstChild?.textContent ?? ""}`;
            }),
        }));
        for (const failure of results.failures) console.log(`FAIL ${failure}`);
        console.log(`${results.passed} passed, ${results.failures.length} failed`);
        if (runError) throw new Error(runError);
    } finally {
        await browser.close();
        server.close();
    }
}

main().catch((e) => {
    console.error(e.message ?? e);
    process.exit(1);
});

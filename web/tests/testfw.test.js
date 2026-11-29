/** @jest-environment node */

const fs = require("fs");
const path = require("path");
const vm = require("vm");
const { JSDOM } = require("jsdom");

const context = vm.createContext({});
for (const file of ["testfw.js", "testfw_selftest.js"]) {
    vm.runInContext(fs.readFileSync(path.join(__dirname, file), "utf8"), context, { filename: file });
}
for (const { description, callback } of vm.runInContext("testreg", context)) {
    test(description, callback);
}

test("browser runner rejects on test failures after reporting all results", async () => {
    const dom = new JSDOM('<div id="tests"></div>');
    const runner = vm.createContext({ document: dom.window.document, setTimeout, console: { error() {} } });
    vm.runInContext(fs.readFileSync(path.join(__dirname, "testfw.js"), "utf8"), runner);
    vm.runInContext(`
        test("failure", () => { throw undefined; });
        test("success", () => {});
    `, runner);
    await expect(vm.runInContext('runTestsAsync(document.getElementById("tests"))', runner)).rejects.toThrow("1 browser test(s) failed");
    const tables = dom.window.document.querySelectorAll("tbody");
    expect(tables[0].querySelectorAll("tr.error")).toHaveLength(1);
    expect(tables[1].querySelectorAll("tr.success")).toHaveLength(1);
    expect(dom.window.document.querySelector(".status-text").innerText).toBe("Done");
});

test("browser runner resolves when every test passes", async () => {
    const dom = new JSDOM('<div id="tests"></div>');
    const runner = vm.createContext({ document: dom.window.document, setTimeout });
    vm.runInContext(fs.readFileSync(path.join(__dirname, "testfw.js"), "utf8"), runner);
    vm.runInContext('test("success", () => {});', runner);
    await expect(vm.runInContext('runTestsAsync(document.getElementById("tests"))', runner)).resolves.toBeUndefined();
});

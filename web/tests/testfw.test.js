/** @jest-environment node */

const fs = require("fs");
const path = require("path");
const vm = require("vm");

const context = vm.createContext({});
for (const file of ["testfw.js", "testfw_selftest.js"]) {
    vm.runInContext(fs.readFileSync(path.join(__dirname, file), "utf8"), context, { filename: file });
}
for (const { description, callback } of vm.runInContext("testreg", context)) {
    test(description, callback);
}

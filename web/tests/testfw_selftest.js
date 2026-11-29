function checkAssertion(description, assertion, shouldPass) {
    let passed = true;
    try {
        assertion();
    } catch (error) {
        passed = false;
    }
    if (passed !== shouldPass) {
        throw new Error(`${description} should ${shouldPass ? "pass" : "fail"}`);
    }
}

test("browser matcher toBeCloseTo self-test", () => {
    const cases = [
        ["close values", () => expect(1.004).toBeCloseTo(1), true],
        ["distant values", () => expect(1.006).toBeCloseTo(1), false],
        ["negated close values", () => expect(1.004).not.toBeCloseTo(1), false],
        ["negated distant values", () => expect(1.006).not.toBeCloseTo(1), true],
        ["NaN actual", () => expect(NaN).toBeCloseTo(1), false],
        ["NaN expected", () => expect(1).toBeCloseTo(NaN), false],
        ["negated NaN", () => expect(NaN).not.toBeCloseTo(1), true],
        ["zero precision", () => expect(1.4).toBeCloseTo(1, 0), true],
        ["zero precision boundary", () => expect(1.5).toBeCloseTo(1, 0), false],
        ["matching infinity", () => expect(Infinity).toBeCloseTo(Infinity), true],
        ["different infinities", () => expect(Infinity).toBeCloseTo(-Infinity), false],
        ["non-number actual", () => expect("1").toBeCloseTo(1), false],
        ["non-number expected", () => expect(1).not.toBeCloseTo("1"), false],
    ];
    for (const [description, assertion, shouldPass] of cases) {
        checkAssertion(description, assertion, shouldPass);
    }
});

test("browser matcher toThrow self-test", () => {
    const boom = () => { throw new TypeError("boom"); };
    const noThrow = () => {};
    const cases = [
        ["throws", () => expect(boom).toThrow(), true],
        ["does not throw", () => expect(noThrow).toThrow(), false],
        ["negated throws", () => expect(boom).not.toThrow(), false],
        ["negated does not throw", () => expect(noThrow).not.toThrow(), true],
        ["matching string", () => expect(boom).toThrow("oo"), true],
        ["mismatching string", () => expect(boom).toThrow("right"), false],
        ["negated matching string", () => expect(boom).not.toThrow("oo"), false],
        ["negated mismatching string", () => expect(boom).not.toThrow("right"), true],
        ["matching regex", () => expect(boom).toThrow(/bo+m/), true],
        ["mismatching regex", () => expect(boom).toThrow(/right/), false],
        ["negated matching regex", () => expect(boom).not.toThrow(/boom/), false],
        ["negated mismatching regex", () => expect(boom).not.toThrow(/right/), true],
        ["matching constructor", () => expect(boom).toThrow(TypeError), true],
        ["mismatching constructor", () => expect(boom).toThrow(RangeError), false],
        ["negated matching constructor", () => expect(boom).not.toThrow(TypeError), false],
        ["matching error", () => expect(boom).toThrow(new Error("boom")), true],
        ["mismatching error", () => expect(boom).toThrow(new Error("wrong")), false],
        ["negated mismatching error", () => expect(boom).not.toThrow(new Error("wrong")), true],
        ["matching error cause", () => expect(() => { throw new Error("outer", { cause: new Error("inner") }); }).toThrow(new Error("outer", { cause: new Error("inner") })), true],
        ["mismatching error cause", () => expect(() => { throw new Error("outer", { cause: new Error("wrong") }); }).toThrow(new Error("outer", { cause: new Error("inner") })), false],
        ["thrown undefined", () => expect(() => { throw undefined; }).toThrow(), true],
        ["thrown string", () => expect(() => { throw "boom"; }).toThrow("oo"), true],
        ["invalid expected", () => expect(noThrow).not.toThrow(null), false],
        ["non-function", () => expect(1).not.toThrow(), false],
    ];
    for (const [description, assertion, shouldPass] of cases) {
        checkAssertion(description, assertion, shouldPass);
    }
});

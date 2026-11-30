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

test("browser matcher failure message self-test", () => {
    const circular = [1];
    circular.push(circular);
    const cases = [
        ["infinity", () => expect(Infinity).toEqual(0), "Expected «Infinity» to equal «0»"],
        ["negative infinity", () => expect(-Infinity).toEqual(0), "Expected «-Infinity» to equal «0»"],
        ["NaN", () => expect(NaN).toEqual(0), "Expected «NaN» to equal «0»"],
        ["nested array", () => expect([[NaN, -Infinity], [1.5, -0]]).toEqual([]), "Expected «[[NaN,-Infinity],[1.5,-0]]» to equal «[]»"],
        ["object", () => expect({ a: Infinity, b: "x", c: null, d: undefined }).toEqual(1), "Expected «{\"a\":Infinity,\"b\":\"x\",\"c\":null,\"d\":undefined}» to equal «1»"],
        ["typed array", () => expect(new Float32Array([NaN, 2])).toEqual(1), "Expected «{\"0\":NaN,\"1\":2}» to equal «1»"],
        ["circular", () => expect(circular).toEqual(1), "Expected «[1,[Circular]]» to equal «1»"],
        ["negative zero", () => expect(0).toBe(-0), "Expected «0» to be «-0»"],
        ["string", () => expect("1").toBe(1), "Expected «\"1\"» to be «1»"],
        ["negated", () => expect(Infinity).not.toBe(Infinity), "Expected «Infinity» to not be «Infinity»"],
    ];
    for (const [description, assertion, message] of cases) {
        let actual;
        try {
            assertion();
        } catch (error) {
            actual = error.message;
        }
        if (actual !== message) {
            throw new Error(`${description} should fail with ${message}; received ${actual}`);
        }
    }
});

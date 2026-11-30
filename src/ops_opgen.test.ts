import { runOpgenTestForward as f, runOpgenTestBackward as b, runReductionTestForward as r, runReductionTestBackward as rb } from "./ops_opgen_test_support";
test("abs([-2])", async () => {
    await f("abs", [[-2]], [[2]]);
});
test("abs([-2]) gradient", async () => {
    await b("abs", [[-2]], [[-1]], false);
});
test("abs([-1])", async () => {
    await f("abs", [[-1]], [[1]]);
});
test("abs([-1]) gradient", async () => {
    await b("abs", [[-1]], [[-1]], false);
});
test("abs([-0.5])", async () => {
    await f("abs", [[-0.5]], [[0.5]]);
});
test("abs([-0.5]) gradient", async () => {
    await b("abs", [[-0.5]], [[-1]], false);
});
test("abs([0])", async () => {
    await f("abs", [[0]], [[0]]);
});
test("abs([0]) gradient", async () => {
    await b("abs", [[0]], [[0]], false);
});
test("abs([0.5])", async () => {
    await f("abs", [[0.5]], [[0.5]]);
});
test("abs([0.5]) gradient", async () => {
    await b("abs", [[0.5]], [[1]], false);
});
test("abs([1])", async () => {
    await f("abs", [[1]], [[1]]);
});
test("abs([1]) gradient", async () => {
    await b("abs", [[1]], [[1]], false);
});
test("abs([2])", async () => {
    await f("abs", [[2]], [[2]]);
});
test("abs([2]) gradient", async () => {
    await b("abs", [[2]], [[1]], false);
});
test("abs_([-2])", async () => {
    await f("abs_", [[-2]], [[2]]);
});
test("abs_([-1])", async () => {
    await f("abs_", [[-1]], [[1]]);
});
test("abs_([-0.5])", async () => {
    await f("abs_", [[-0.5]], [[0.5]]);
});
test("abs_([0])", async () => {
    await f("abs_", [[0]], [[0]]);
});
test("abs_([0.5])", async () => {
    await f("abs_", [[0.5]], [[0.5]]);
});
test("abs_([1])", async () => {
    await f("abs_", [[1]], [[1]]);
});
test("abs_([2])", async () => {
    await f("abs_", [[2]], [[2]]);
});
test("acos([-2])", async () => {
    await f("acos", [[-2]], [["NaN"]]);
});
test("acos([-2]) gradient", async () => {
    await b("acos", [[-2]], [["NaN"]], false);
});
test("acos([-1])", async () => {
    await f("acos", [[-1]], [[3.1415927410125732]]);
});
test("acos([-1]) gradient", async () => {
    await b("acos", [[-1]], [["-Inf"]], false);
});
test("acos([-0.5])", async () => {
    await f("acos", [[-0.5]], [[2.094395160675049]]);
});
test("acos([-0.5]) gradient", async () => {
    await b("acos", [[-0.5]], [[-1.154700517654419]], false);
});
test("acos([0])", async () => {
    await f("acos", [[0]], [[1.5707963705062866]]);
});
test("acos([0]) gradient", async () => {
    await b("acos", [[0]], [[-1]], false);
});
test("acos([0.5])", async () => {
    await f("acos", [[0.5]], [[1.0471975803375244]]);
});
test("acos([0.5]) gradient", async () => {
    await b("acos", [[0.5]], [[-1.154700517654419]], false);
});
test("acos([1])", async () => {
    await f("acos", [[1]], [[0]]);
});
test("acos([1]) gradient", async () => {
    await b("acos", [[1]], [["-Inf"]], false);
});
test("acos([2])", async () => {
    await f("acos", [[2]], [["NaN"]]);
});
test("acos([2]) gradient", async () => {
    await b("acos", [[2]], [["NaN"]], false);
});
test("acos_([-2])", async () => {
    await f("acos_", [[-2]], [["NaN"]]);
});
test("acos_([-1])", async () => {
    await f("acos_", [[-1]], [[3.1415927410125732]]);
});
test("acos_([-0.5])", async () => {
    await f("acos_", [[-0.5]], [[2.094395160675049]]);
});
test("acos_([0])", async () => {
    await f("acos_", [[0]], [[1.5707963705062866]]);
});
test("acos_([0.5])", async () => {
    await f("acos_", [[0.5]], [[1.0471975803375244]]);
});
test("acos_([1])", async () => {
    await f("acos_", [[1]], [[0]]);
});
test("acos_([2])", async () => {
    await f("acos_", [[2]], [["NaN"]]);
});
test("acosh([-2])", async () => {
    await f("acosh", [[-2]], [["NaN"]]);
});
test("acosh([-2]) gradient", async () => {
    await b("acosh", [[-2]], [[0.5773502588272095]], false);
});
test("acosh([-1])", async () => {
    await f("acosh", [[-1]], [["NaN"]]);
});
test("acosh([-1]) gradient", async () => {
    await b("acosh", [[-1]], [["+Inf"]], false);
});
test("acosh([-0.5])", async () => {
    await f("acosh", [[-0.5]], [["NaN"]]);
});
test("acosh([-0.5]) gradient", async () => {
    await b("acosh", [[-0.5]], [["NaN"]], false);
});
test("acosh([0])", async () => {
    await f("acosh", [[0]], [["NaN"]]);
});
test("acosh([0]) gradient", async () => {
    await b("acosh", [[0]], [["NaN"]], false);
});
test("acosh([0.5])", async () => {
    await f("acosh", [[0.5]], [["NaN"]]);
});
test("acosh([0.5]) gradient", async () => {
    await b("acosh", [[0.5]], [["NaN"]], false);
});
test("acosh([1])", async () => {
    await f("acosh", [[1]], [[0]]);
});
test("acosh([1]) gradient", async () => {
    await b("acosh", [[1]], [["+Inf"]], false);
});
test("acosh([2])", async () => {
    await f("acosh", [[2]], [[1.316957950592041]]);
});
test("acosh([2]) gradient", async () => {
    await b("acosh", [[2]], [[0.5773502588272095]], false);
});
test("acosh_([-2])", async () => {
    await f("acosh_", [[-2]], [["NaN"]]);
});
test("acosh_([-1])", async () => {
    await f("acosh_", [[-1]], [["NaN"]]);
});
test("acosh_([-0.5])", async () => {
    await f("acosh_", [[-0.5]], [["NaN"]]);
});
test("acosh_([0])", async () => {
    await f("acosh_", [[0]], [["NaN"]]);
});
test("acosh_([0.5])", async () => {
    await f("acosh_", [[0.5]], [["NaN"]]);
});
test("acosh_([1])", async () => {
    await f("acosh_", [[1]], [[0]]);
});
test("acosh_([2])", async () => {
    await f("acosh_", [[2]], [[1.316957950592041]]);
});
test("add([-0.5], -0.5)", async () => {
    await f("add", [[-0.5],-0.5], [[-1]]);
});
test("add([-0.5], -0.5) gradient", async () => {
    await b("add", [[-0.5],-0.5], [[1],0], false);
});
test("add([-0.5], [0])", async () => {
    await f("add", [[-0.5],[0]], [[-0.5]]);
});
test("add([-0.5], [0]) gradient", async () => {
    await b("add", [[-0.5],[0]], [[1],[1]], false);
});
test("add([-0.5], [0.30000001192092896])", async () => {
    await f("add", [[-0.5],[0.30000001192092896]], [[-0.19999998807907104]]);
});
test("add([-0.5], [0.30000001192092896]) gradient", async () => {
    await b("add", [[-0.5],[0.30000001192092896]], [[1],[1]], false);
});
test("add([0], [-0.5])", async () => {
    await f("add", [[0],[-0.5]], [[-0.5]]);
});
test("add([0], [-0.5]) gradient", async () => {
    await b("add", [[0],[-0.5]], [[1],[1]], false);
});
test("add([0], [0])", async () => {
    await f("add", [[0],[0]], [[0]]);
});
test("add([0], [0]) gradient", async () => {
    await b("add", [[0],[0]], [[1],[1]], false);
});
test("add([0], [0.30000001192092896])", async () => {
    await f("add", [[0],[0.30000001192092896]], [[0.30000001192092896]]);
});
test("add([0], [0.30000001192092896]) gradient", async () => {
    await b("add", [[0],[0.30000001192092896]], [[1],[1]], false);
});
test("add([0.30000001192092896], [-0.5])", async () => {
    await f("add", [[0.30000001192092896],[-0.5]], [[-0.19999998807907104]]);
});
test("add([0.30000001192092896], [-0.5]) gradient", async () => {
    await b("add", [[0.30000001192092896],[-0.5]], [[1],[1]], false);
});
test("add([0.30000001192092896], [0])", async () => {
    await f("add", [[0.30000001192092896],[0]], [[0.30000001192092896]]);
});
test("add([0.30000001192092896], [0]) gradient", async () => {
    await b("add", [[0.30000001192092896],[0]], [[1],[1]], false);
});
test("add([0.30000001192092896], [0.30000001192092896])", async () => {
    await f("add", [[0.30000001192092896],[0.30000001192092896]], [[0.6000000238418579]]);
});
test("add([0.30000001192092896], [0.30000001192092896]) gradient", async () => {
    await b("add", [[0.30000001192092896],[0.30000001192092896]], [[1],[1]], false);
});
test("add([1], [3])", async () => {
    await f("add", [[1],[3]], [[4]]);
});
test("add([1], [3]) gradient", async () => {
    await b("add", [[1],[3]], [[1],[1]], false);
});
test("add([1], 3)", async () => {
    await f("add", [[1],3], [[4]]);
});
test("add([1], 3) gradient", async () => {
    await b("add", [[1],3], [[1],0], false);
});
test("add([1], [3], 0)", async () => {
    await f("add", [[1],[3],0], [[1]]);
});
test("add([1], [3], 0) gradient", async () => {
    await b("add", [[1],[3],0], [[1],[0]], false);
});
test("add([1], 3, 0)", async () => {
    await f("add", [[1],3,0], [[1]]);
});
test("add([1], 3, 0) gradient", async () => {
    await b("add", [[1],3,0], [[1],0], false);
});
test("add([1], [3], 2)", async () => {
    await f("add", [[1],[3],2], [[7]]);
});
test("add([1], [3], 2) gradient", async () => {
    await b("add", [[1],[3],2], [[1],[2]], false);
});
test("add([1], 3, 2)", async () => {
    await f("add", [[1],3,2], [[7]]);
});
test("add([1], 3, 2) gradient", async () => {
    await b("add", [[1],3,2], [[1],0], false);
});
test("add([1], [3], -3)", async () => {
    await f("add", [[1],[3],-3], [[-8]]);
});
test("add([1], [3], -3) gradient", async () => {
    await b("add", [[1],[3],-3], [[1],[-3]], false);
});
test("add([1], 3, -3)", async () => {
    await f("add", [[1],3,-3], [[-8]]);
});
test("add([1], 3, -3) gradient", async () => {
    await b("add", [[1],3,-3], [[1],0], false);
});
test("add_([-0.5], [-0.5])", async () => {
    await f("add_", [[-0.5],[-0.5]], [[-1]]);
});
test("add_([-0.5], [0])", async () => {
    await f("add_", [[-0.5],[0]], [[-0.5]]);
});
test("add_([-0.5], [0.30000001192092896])", async () => {
    await f("add_", [[-0.5],[0.30000001192092896]], [[-0.19999998807907104]]);
});
test("add_([0], [-0.5])", async () => {
    await f("add_", [[0],[-0.5]], [[-0.5]]);
});
test("add_([0], [0])", async () => {
    await f("add_", [[0],[0]], [[0]]);
});
test("add_([0], [0.30000001192092896])", async () => {
    await f("add_", [[0],[0.30000001192092896]], [[0.30000001192092896]]);
});
test("add_([0.30000001192092896], [-0.5])", async () => {
    await f("add_", [[0.30000001192092896],[-0.5]], [[-0.19999998807907104]]);
});
test("add_([0.30000001192092896], [0])", async () => {
    await f("add_", [[0.30000001192092896],[0]], [[0.30000001192092896]]);
});
test("add_([0.30000001192092896], [0.30000001192092896])", async () => {
    await f("add_", [[0.30000001192092896],[0.30000001192092896]], [[0.6000000238418579]]);
});
test("add_([1], [3])", async () => {
    await f("add_", [[1],[3]], [[4]]);
});
test("add_([1], 3)", async () => {
    await f("add_", [[1],3], [[4]]);
});
test("add_([1], [3], 0)", async () => {
    await f("add_", [[1],[3],0], [[1]]);
});
test("add_([1], 3, 0)", async () => {
    await f("add_", [[1],3,0], [[1]]);
});
test("add_([1], [3], 2)", async () => {
    await f("add_", [[1],[3],2], [[7]]);
});
test("add_([1], 3, 2)", async () => {
    await f("add_", [[1],3,2], [[7]]);
});
test("add_([1], [3], -3)", async () => {
    await f("add_", [[1],[3],-3], [[-8]]);
});
test("add_([1], 3, -3)", async () => {
    await f("add_", [[1],3,-3], [[-8]]);
});
test("asin([-2])", async () => {
    await f("asin", [[-2]], [["NaN"]]);
});
test("asin([-2]) gradient", async () => {
    await b("asin", [[-2]], [["NaN"]], false);
});
test("asin([-1])", async () => {
    await f("asin", [[-1]], [[-1.5707963705062866]]);
});
test("asin([-1]) gradient", async () => {
    await b("asin", [[-1]], [["+Inf"]], false);
});
test("asin([-0.5])", async () => {
    await f("asin", [[-0.5]], [[-0.5235987901687622]]);
});
test("asin([-0.5]) gradient", async () => {
    await b("asin", [[-0.5]], [[1.154700517654419]], false);
});
test("asin([0])", async () => {
    await f("asin", [[0]], [[0]]);
});
test("asin([0]) gradient", async () => {
    await b("asin", [[0]], [[1]], false);
});
test("asin([0.5])", async () => {
    await f("asin", [[0.5]], [[0.5235987901687622]]);
});
test("asin([0.5]) gradient", async () => {
    await b("asin", [[0.5]], [[1.154700517654419]], false);
});
test("asin([1])", async () => {
    await f("asin", [[1]], [[1.5707963705062866]]);
});
test("asin([1]) gradient", async () => {
    await b("asin", [[1]], [["+Inf"]], false);
});
test("asin([2])", async () => {
    await f("asin", [[2]], [["NaN"]]);
});
test("asin([2]) gradient", async () => {
    await b("asin", [[2]], [["NaN"]], false);
});
test("asin_([-2])", async () => {
    await f("asin_", [[-2]], [["NaN"]]);
});
test("asin_([-1])", async () => {
    await f("asin_", [[-1]], [[-1.5707963705062866]]);
});
test("asin_([-0.5])", async () => {
    await f("asin_", [[-0.5]], [[-0.5235987901687622]]);
});
test("asin_([0])", async () => {
    await f("asin_", [[0]], [[0]]);
});
test("asin_([0.5])", async () => {
    await f("asin_", [[0.5]], [[0.5235987901687622]]);
});
test("asin_([1])", async () => {
    await f("asin_", [[1]], [[1.5707963705062866]]);
});
test("asin_([2])", async () => {
    await f("asin_", [[2]], [["NaN"]]);
});
test("asinh([-2])", async () => {
    await f("asinh", [[-2]], [[-1.4436354637145996]]);
});
test("asinh([-2]) gradient", async () => {
    await b("asinh", [[-2]], [[0.4472135901451111]], false);
});
test("asinh([-1])", async () => {
    await f("asinh", [[-1]], [[-0.8813735842704773]]);
});
test("asinh([-1]) gradient", async () => {
    await b("asinh", [[-1]], [[0.7071067690849304]], false);
});
test("asinh([-0.5])", async () => {
    await f("asinh", [[-0.5]], [[-0.4812118113040924]]);
});
test("asinh([-0.5]) gradient", async () => {
    await b("asinh", [[-0.5]], [[0.8944271802902222]], false);
});
test("asinh([0])", async () => {
    await f("asinh", [[0]], [[0]]);
});
test("asinh([0]) gradient", async () => {
    await b("asinh", [[0]], [[1]], false);
});
test("asinh([0.5])", async () => {
    await f("asinh", [[0.5]], [[0.4812118113040924]]);
});
test("asinh([0.5]) gradient", async () => {
    await b("asinh", [[0.5]], [[0.8944271802902222]], false);
});
test("asinh([1])", async () => {
    await f("asinh", [[1]], [[0.8813735842704773]]);
});
test("asinh([1]) gradient", async () => {
    await b("asinh", [[1]], [[0.7071067690849304]], false);
});
test("asinh([2])", async () => {
    await f("asinh", [[2]], [[1.4436354637145996]]);
});
test("asinh([2]) gradient", async () => {
    await b("asinh", [[2]], [[0.4472135901451111]], false);
});
test("asinh_([-2])", async () => {
    await f("asinh_", [[-2]], [[-1.4436354637145996]]);
});
test("asinh_([-1])", async () => {
    await f("asinh_", [[-1]], [[-0.8813735842704773]]);
});
test("asinh_([-0.5])", async () => {
    await f("asinh_", [[-0.5]], [[-0.4812118113040924]]);
});
test("asinh_([0])", async () => {
    await f("asinh_", [[0]], [[0]]);
});
test("asinh_([0.5])", async () => {
    await f("asinh_", [[0.5]], [[0.4812118113040924]]);
});
test("asinh_([1])", async () => {
    await f("asinh_", [[1]], [[0.8813735842704773]]);
});
test("asinh_([2])", async () => {
    await f("asinh_", [[2]], [[1.4436354637145996]]);
});
test("atan([-2])", async () => {
    await f("atan", [[-2]], [[-1.1071487665176392]]);
});
test("atan([-2]) gradient", async () => {
    await b("atan", [[-2]], [[0.20000000298023224]], false);
});
test("atan([-1])", async () => {
    await f("atan", [[-1]], [[-0.7853981256484985]]);
});
test("atan([-1]) gradient", async () => {
    await b("atan", [[-1]], [[0.5]], false);
});
test("atan([-0.5])", async () => {
    await f("atan", [[-0.5]], [[-0.46364760398864746]]);
});
test("atan([-0.5]) gradient", async () => {
    await b("atan", [[-0.5]], [[0.800000011920929]], false);
});
test("atan([0])", async () => {
    await f("atan", [[0]], [[0]]);
});
test("atan([0]) gradient", async () => {
    await b("atan", [[0]], [[1]], false);
});
test("atan([0.5])", async () => {
    await f("atan", [[0.5]], [[0.46364760398864746]]);
});
test("atan([0.5]) gradient", async () => {
    await b("atan", [[0.5]], [[0.800000011920929]], false);
});
test("atan([1])", async () => {
    await f("atan", [[1]], [[0.7853981256484985]]);
});
test("atan([1]) gradient", async () => {
    await b("atan", [[1]], [[0.5]], false);
});
test("atan([2])", async () => {
    await f("atan", [[2]], [[1.1071487665176392]]);
});
test("atan([2]) gradient", async () => {
    await b("atan", [[2]], [[0.20000000298023224]], false);
});
test("atan_([-2])", async () => {
    await f("atan_", [[-2]], [[-1.1071487665176392]]);
});
test("atan_([-1])", async () => {
    await f("atan_", [[-1]], [[-0.7853981256484985]]);
});
test("atan_([-0.5])", async () => {
    await f("atan_", [[-0.5]], [[-0.46364760398864746]]);
});
test("atan_([0])", async () => {
    await f("atan_", [[0]], [[0]]);
});
test("atan_([0.5])", async () => {
    await f("atan_", [[0.5]], [[0.46364760398864746]]);
});
test("atan_([1])", async () => {
    await f("atan_", [[1]], [[0.7853981256484985]]);
});
test("atan_([2])", async () => {
    await f("atan_", [[2]], [[1.1071487665176392]]);
});
test("atan2([-0.5], [-0.5])", async () => {
    await f("atan2", [[-0.5],[-0.5]], [[-2.356194496154785]]);
});
test("atan2([-0.5], [-0.5]) gradient", async () => {
    await b("atan2", [[-0.5],[-0.5]], [[-1],[1]], false);
});
test("atan2([-0.5], [0])", async () => {
    await f("atan2", [[-0.5],[0]], [[-1.5707963705062866]]);
});
test("atan2([-0.5], [0]) gradient", async () => {
    await b("atan2", [[-0.5],[0]], [[0],[2]], false);
});
test("atan2([-0.5], [0.30000001192092896])", async () => {
    await f("atan2", [[-0.5],[0.30000001192092896]], [[-1.0303767919540405]]);
});
test("atan2([-0.5], [0.30000001192092896]) gradient", async () => {
    await b("atan2", [[-0.5],[0.30000001192092896]], [[0.8823529481887817],[1.470588207244873]], false);
});
test("atan2([0], [-0.5])", async () => {
    await f("atan2", [[0],[-0.5]], [[3.141592502593994]]);
});
test("atan2([0], [-0.5]) gradient", async () => {
    await b("atan2", [[0],[-0.5]], [[-2],[0]], false);
});
test("atan2([0], [0])", async () => {
    await f("atan2", [[0],[0]], [[0]]);
});
test("atan2([0], [0]) gradient", async () => {
    await b("atan2", [[0],[0]], [[0],[0]], false);
});
test("atan2([0], [0.30000001192092896])", async () => {
    await f("atan2", [[0],[0.30000001192092896]], [[0]]);
});
test("atan2([0], [0.30000001192092896]) gradient", async () => {
    await b("atan2", [[0],[0.30000001192092896]], [[3.3333332538604736],[0]], false);
});
test("atan2([0.30000001192092896], [-0.5])", async () => {
    await f("atan2", [[0.30000001192092896],[-0.5]], [[2.601173162460327]]);
});
test("atan2([0.30000001192092896], [-0.5]) gradient", async () => {
    await b("atan2", [[0.30000001192092896],[-0.5]], [[-1.470588207244873],[-0.8823529481887817]], false);
});
test("atan2([0.30000001192092896], [0])", async () => {
    await f("atan2", [[0.30000001192092896],[0]], [[1.5707963705062866]]);
});
test("atan2([0.30000001192092896], [0]) gradient", async () => {
    await b("atan2", [[0.30000001192092896],[0]], [[0],[-3.3333332538604736]], false);
});
test("atan2([0.30000001192092896], [0.30000001192092896])", async () => {
    await f("atan2", [[0.30000001192092896],[0.30000001192092896]], [[0.7853981852531433]]);
});
test("atan2([0.30000001192092896], [0.30000001192092896]) gradient", async () => {
    await b("atan2", [[0.30000001192092896],[0.30000001192092896]], [[1.6666666269302368],[-1.6666666269302368]], false);
});
test("atan2([0], [-1])", async () => {
    await f("atan2", [[0],[-1]], [[3.141592502593994]]);
});
test("atan2([0], [-1]) gradient", async () => {
    await b("atan2", [[0],[-1]], [[-1],[0]], false);
});
test("atan2([1], [0])", async () => {
    await f("atan2", [[1],[0]], [[1.5707963705062866]]);
});
test("atan2([1], [0]) gradient", async () => {
    await b("atan2", [[1],[0]], [[0],[-1]], false);
});
test("atan2([0], [1])", async () => {
    await f("atan2", [[0],[1]], [[0]]);
});
test("atan2([0], [1]) gradient", async () => {
    await b("atan2", [[0],[1]], [[1],[0]], false);
});
test("atan2([-1], [0])", async () => {
    await f("atan2", [[-1],[0]], [[-1.5707963705062866]]);
});
test("atan2([-1], [0]) gradient", async () => {
    await b("atan2", [[-1],[0]], [[0],[1]], false);
});
test("atan2_([-0.5], [-0.5])", async () => {
    await f("atan2_", [[-0.5],[-0.5]], [[-2.356194496154785]]);
});
test("atan2_([-0.5], [0])", async () => {
    await f("atan2_", [[-0.5],[0]], [[-1.5707963705062866]]);
});
test("atan2_([-0.5], [0.30000001192092896])", async () => {
    await f("atan2_", [[-0.5],[0.30000001192092896]], [[-1.0303767919540405]]);
});
test("atan2_([0], [-0.5])", async () => {
    await f("atan2_", [[0],[-0.5]], [[3.141592502593994]]);
});
test("atan2_([0], [0])", async () => {
    await f("atan2_", [[0],[0]], [[0]]);
});
test("atan2_([0], [0.30000001192092896])", async () => {
    await f("atan2_", [[0],[0.30000001192092896]], [[0]]);
});
test("atan2_([0.30000001192092896], [-0.5])", async () => {
    await f("atan2_", [[0.30000001192092896],[-0.5]], [[2.601173162460327]]);
});
test("atan2_([0.30000001192092896], [0])", async () => {
    await f("atan2_", [[0.30000001192092896],[0]], [[1.5707963705062866]]);
});
test("atan2_([0.30000001192092896], [0.30000001192092896])", async () => {
    await f("atan2_", [[0.30000001192092896],[0.30000001192092896]], [[0.7853981852531433]]);
});
test("atan2_([0], [-1])", async () => {
    await f("atan2_", [[0],[-1]], [[3.141592502593994]]);
});
test("atan2_([1], [0])", async () => {
    await f("atan2_", [[1],[0]], [[1.5707963705062866]]);
});
test("atan2_([0], [1])", async () => {
    await f("atan2_", [[0],[1]], [[0]]);
});
test("atan2_([-1], [0])", async () => {
    await f("atan2_", [[-1],[0]], [[-1.5707963705062866]]);
});
test("ceil([-2])", async () => {
    await f("ceil", [[-2]], [[-2]]);
});
test("ceil([-2]) gradient", async () => {
    await b("ceil", [[-2]], [[0]], false);
});
test("ceil([-1])", async () => {
    await f("ceil", [[-1]], [[-1]]);
});
test("ceil([-1]) gradient", async () => {
    await b("ceil", [[-1]], [[0]], false);
});
test("ceil([-0.5])", async () => {
    await f("ceil", [[-0.5]], [[0]]);
});
test("ceil([-0.5]) gradient", async () => {
    await b("ceil", [[-0.5]], [[0]], false);
});
test("ceil([0])", async () => {
    await f("ceil", [[0]], [[0]]);
});
test("ceil([0]) gradient", async () => {
    await b("ceil", [[0]], [[0]], false);
});
test("ceil([0.5])", async () => {
    await f("ceil", [[0.5]], [[1]]);
});
test("ceil([0.5]) gradient", async () => {
    await b("ceil", [[0.5]], [[0]], false);
});
test("ceil([1])", async () => {
    await f("ceil", [[1]], [[1]]);
});
test("ceil([1]) gradient", async () => {
    await b("ceil", [[1]], [[0]], false);
});
test("ceil([2])", async () => {
    await f("ceil", [[2]], [[2]]);
});
test("ceil([2]) gradient", async () => {
    await b("ceil", [[2]], [[0]], false);
});
test("ceil_([-2])", async () => {
    await f("ceil_", [[-2]], [[-2]]);
});
test("ceil_([-1])", async () => {
    await f("ceil_", [[-1]], [[-1]]);
});
test("ceil_([-0.5])", async () => {
    await f("ceil_", [[-0.5]], [[0]]);
});
test("ceil_([0])", async () => {
    await f("ceil_", [[0]], [[0]]);
});
test("ceil_([0.5])", async () => {
    await f("ceil_", [[0.5]], [[1]]);
});
test("ceil_([1])", async () => {
    await f("ceil_", [[1]], [[1]]);
});
test("ceil_([2])", async () => {
    await f("ceil_", [[2]], [[2]]);
});
test("copysign([-0.5], -0.5)", async () => {
    await f("copysign", [[-0.5],-0.5], [[-0.5]]);
});
test("copysign([-0.5], -0.5) gradient", async () => {
    await b("copysign", [[-0.5],-0.5], [[1],0], false);
});
test("copysign([-0.5], [0])", async () => {
    await f("copysign", [[-0.5],[0]], [[0.5]]);
});
test("copysign([-0.5], [0]) gradient", async () => {
    await b("copysign", [[-0.5],[0]], [[-1],[0]], false);
});
test("copysign([-0.5], [0.30000001192092896])", async () => {
    await f("copysign", [[-0.5],[0.30000001192092896]], [[0.5]]);
});
test("copysign([-0.5], [0.30000001192092896]) gradient", async () => {
    await b("copysign", [[-0.5],[0.30000001192092896]], [[-1],[0]], false);
});
test("copysign([0], [-0.5])", async () => {
    await f("copysign", [[0],[-0.5]], [[0]]);
});
test("copysign([0], [-0.5]) gradient", async () => {
    await b("copysign", [[0],[-0.5]], [[0],[0]], false);
});
test("copysign([0], [0])", async () => {
    await f("copysign", [[0],[0]], [[0]]);
});
test("copysign([0], [0]) gradient", async () => {
    await b("copysign", [[0],[0]], [[0],[0]], false);
});
test("copysign([0], [0.30000001192092896])", async () => {
    await f("copysign", [[0],[0.30000001192092896]], [[0]]);
});
test("copysign([0], [0.30000001192092896]) gradient", async () => {
    await b("copysign", [[0],[0.30000001192092896]], [[0],[0]], false);
});
test("copysign([0.30000001192092896], [-0.5])", async () => {
    await f("copysign", [[0.30000001192092896],[-0.5]], [[-0.30000001192092896]]);
});
test("copysign([0.30000001192092896], [-0.5]) gradient", async () => {
    await b("copysign", [[0.30000001192092896],[-0.5]], [[-1],[0]], false);
});
test("copysign([0.30000001192092896], [0])", async () => {
    await f("copysign", [[0.30000001192092896],[0]], [[0.30000001192092896]]);
});
test("copysign([0.30000001192092896], [0]) gradient", async () => {
    await b("copysign", [[0.30000001192092896],[0]], [[1],[0]], false);
});
test("copysign([0.30000001192092896], [0.30000001192092896])", async () => {
    await f("copysign", [[0.30000001192092896],[0.30000001192092896]], [[0.30000001192092896]]);
});
test("copysign([0.30000001192092896], [0.30000001192092896]) gradient", async () => {
    await b("copysign", [[0.30000001192092896],[0.30000001192092896]], [[1],[0]], false);
});
test("copysign_([-0.5], [-0.5])", async () => {
    await f("copysign_", [[-0.5],[-0.5]], [[-0.5]]);
});
test("copysign_([-0.5], [0])", async () => {
    await f("copysign_", [[-0.5],[0]], [[0.5]]);
});
test("copysign_([-0.5], [0.30000001192092896])", async () => {
    await f("copysign_", [[-0.5],[0.30000001192092896]], [[0.5]]);
});
test("copysign_([0], [-0.5])", async () => {
    await f("copysign_", [[0],[-0.5]], [[0]]);
});
test("copysign_([0], [0])", async () => {
    await f("copysign_", [[0],[0]], [[0]]);
});
test("copysign_([0], [0.30000001192092896])", async () => {
    await f("copysign_", [[0],[0.30000001192092896]], [[0]]);
});
test("copysign_([0.30000001192092896], [-0.5])", async () => {
    await f("copysign_", [[0.30000001192092896],[-0.5]], [[-0.30000001192092896]]);
});
test("copysign_([0.30000001192092896], [0])", async () => {
    await f("copysign_", [[0.30000001192092896],[0]], [[0.30000001192092896]]);
});
test("copysign_([0.30000001192092896], [0.30000001192092896])", async () => {
    await f("copysign_", [[0.30000001192092896],[0.30000001192092896]], [[0.30000001192092896]]);
});
test("cos([-2])", async () => {
    await f("cos", [[-2]], [[-0.416146844625473]]);
});
test("cos([-2]) gradient", async () => {
    await b("cos", [[-2]], [[0.9092974066734314]], false);
});
test("cos([-1])", async () => {
    await f("cos", [[-1]], [[0.5403023362159729]]);
});
test("cos([-1]) gradient", async () => {
    await b("cos", [[-1]], [[0.8414709568023682]], false);
});
test("cos([-0.5])", async () => {
    await f("cos", [[-0.5]], [[0.8775825500488281]]);
});
test("cos([-0.5]) gradient", async () => {
    await b("cos", [[-0.5]], [[0.4794255495071411]], false);
});
test("cos([0])", async () => {
    await f("cos", [[0]], [[1]]);
});
test("cos([0]) gradient", async () => {
    await b("cos", [[0]], [[0]], false);
});
test("cos([0.5])", async () => {
    await f("cos", [[0.5]], [[0.8775825500488281]]);
});
test("cos([0.5]) gradient", async () => {
    await b("cos", [[0.5]], [[-0.4794255495071411]], false);
});
test("cos([1])", async () => {
    await f("cos", [[1]], [[0.5403023362159729]]);
});
test("cos([1]) gradient", async () => {
    await b("cos", [[1]], [[-0.8414709568023682]], false);
});
test("cos([2])", async () => {
    await f("cos", [[2]], [[-0.416146844625473]]);
});
test("cos([2]) gradient", async () => {
    await b("cos", [[2]], [[-0.9092974066734314]], false);
});
test("cos_([-2])", async () => {
    await f("cos_", [[-2]], [[-0.416146844625473]]);
});
test("cos_([-1])", async () => {
    await f("cos_", [[-1]], [[0.5403023362159729]]);
});
test("cos_([-0.5])", async () => {
    await f("cos_", [[-0.5]], [[0.8775825500488281]]);
});
test("cos_([0])", async () => {
    await f("cos_", [[0]], [[1]]);
});
test("cos_([0.5])", async () => {
    await f("cos_", [[0.5]], [[0.8775825500488281]]);
});
test("cos_([1])", async () => {
    await f("cos_", [[1]], [[0.5403023362159729]]);
});
test("cos_([2])", async () => {
    await f("cos_", [[2]], [[-0.416146844625473]]);
});
test("cosh([-2])", async () => {
    await f("cosh", [[-2]], [[3.762195587158203]]);
});
test("cosh([-2]) gradient", async () => {
    await b("cosh", [[-2]], [[-3.6268603801727295]], false);
});
test("cosh([-1])", async () => {
    await f("cosh", [[-1]], [[1.5430806875228882]]);
});
test("cosh([-1]) gradient", async () => {
    await b("cosh", [[-1]], [[-1.175201177597046]], false);
});
test("cosh([-0.5])", async () => {
    await f("cosh", [[-0.5]], [[1.1276259422302246]]);
});
test("cosh([-0.5]) gradient", async () => {
    await b("cosh", [[-0.5]], [[-0.5210952758789062]], false);
});
test("cosh([0])", async () => {
    await f("cosh", [[0]], [[1]]);
});
test("cosh([0]) gradient", async () => {
    await b("cosh", [[0]], [[0]], false);
});
test("cosh([0.5])", async () => {
    await f("cosh", [[0.5]], [[1.1276259422302246]]);
});
test("cosh([0.5]) gradient", async () => {
    await b("cosh", [[0.5]], [[0.5210952758789062]], false);
});
test("cosh([1])", async () => {
    await f("cosh", [[1]], [[1.5430806875228882]]);
});
test("cosh([1]) gradient", async () => {
    await b("cosh", [[1]], [[1.175201177597046]], false);
});
test("cosh([2])", async () => {
    await f("cosh", [[2]], [[3.762195587158203]]);
});
test("cosh([2]) gradient", async () => {
    await b("cosh", [[2]], [[3.6268603801727295]], false);
});
test("cosh_([-2])", async () => {
    await f("cosh_", [[-2]], [[3.762195587158203]]);
});
test("cosh_([-1])", async () => {
    await f("cosh_", [[-1]], [[1.5430806875228882]]);
});
test("cosh_([-0.5])", async () => {
    await f("cosh_", [[-0.5]], [[1.1276259422302246]]);
});
test("cosh_([0])", async () => {
    await f("cosh_", [[0]], [[1]]);
});
test("cosh_([0.5])", async () => {
    await f("cosh_", [[0.5]], [[1.1276259422302246]]);
});
test("cosh_([1])", async () => {
    await f("cosh_", [[1]], [[1.5430806875228882]]);
});
test("cosh_([2])", async () => {
    await f("cosh_", [[2]], [[3.762195587158203]]);
});
test("deg2rad([-2])", async () => {
    await f("deg2rad", [[-2]], [[-0.03490658476948738]]);
});
test("deg2rad([-2]) gradient", async () => {
    await b("deg2rad", [[-2]], [[0.01745329238474369]], false);
});
test("deg2rad([-1])", async () => {
    await f("deg2rad", [[-1]], [[-0.01745329238474369]]);
});
test("deg2rad([-1]) gradient", async () => {
    await b("deg2rad", [[-1]], [[0.01745329238474369]], false);
});
test("deg2rad([-0.5])", async () => {
    await f("deg2rad", [[-0.5]], [[-0.008726646192371845]]);
});
test("deg2rad([-0.5]) gradient", async () => {
    await b("deg2rad", [[-0.5]], [[0.01745329238474369]], false);
});
test("deg2rad([0])", async () => {
    await f("deg2rad", [[0]], [[0]]);
});
test("deg2rad([0]) gradient", async () => {
    await b("deg2rad", [[0]], [[0.01745329238474369]], false);
});
test("deg2rad([0.5])", async () => {
    await f("deg2rad", [[0.5]], [[0.008726646192371845]]);
});
test("deg2rad([0.5]) gradient", async () => {
    await b("deg2rad", [[0.5]], [[0.01745329238474369]], false);
});
test("deg2rad([1])", async () => {
    await f("deg2rad", [[1]], [[0.01745329238474369]]);
});
test("deg2rad([1]) gradient", async () => {
    await b("deg2rad", [[1]], [[0.01745329238474369]], false);
});
test("deg2rad([2])", async () => {
    await f("deg2rad", [[2]], [[0.03490658476948738]]);
});
test("deg2rad([2]) gradient", async () => {
    await b("deg2rad", [[2]], [[0.01745329238474369]], false);
});
test("deg2rad_([-2])", async () => {
    await f("deg2rad_", [[-2]], [[-0.03490658476948738]]);
});
test("deg2rad_([-1])", async () => {
    await f("deg2rad_", [[-1]], [[-0.01745329238474369]]);
});
test("deg2rad_([-0.5])", async () => {
    await f("deg2rad_", [[-0.5]], [[-0.008726646192371845]]);
});
test("deg2rad_([0])", async () => {
    await f("deg2rad_", [[0]], [[0]]);
});
test("deg2rad_([0.5])", async () => {
    await f("deg2rad_", [[0.5]], [[0.008726646192371845]]);
});
test("deg2rad_([1])", async () => {
    await f("deg2rad_", [[1]], [[0.01745329238474369]]);
});
test("deg2rad_([2])", async () => {
    await f("deg2rad_", [[2]], [[0.03490658476948738]]);
});
test("div([-0.5], -0.5)", async () => {
    await f("div", [[-0.5],-0.5], [[1]]);
});
test("div([-0.5], -0.5) gradient", async () => {
    await b("div", [[-0.5],-0.5], [[-2],0], false);
});
test("div([-0.5], [0])", async () => {
    await f("div", [[-0.5],[0]], [["-Inf"]]);
});
test("div([-0.5], [0]) gradient", async () => {
    await b("div", [[-0.5],[0]], [["+Inf"],["+Inf"]], false);
});
test("div([-0.5], [0.30000001192092896])", async () => {
    await f("div", [[-0.5],[0.30000001192092896]], [[-1.6666666269302368]]);
});
test("div([-0.5], [0.30000001192092896]) gradient", async () => {
    await b("div", [[-0.5],[0.30000001192092896]], [[3.3333332538604736],[5.55555534362793]], false);
});
test("div([0], [-0.5])", async () => {
    await f("div", [[0],[-0.5]], [[0]]);
});
test("div([0], [-0.5]) gradient", async () => {
    await b("div", [[0],[-0.5]], [[-2],[0]], false);
});
test("div([0], [0])", async () => {
    await f("div", [[0],[0]], [["NaN"]]);
});
test("div([0], [0]) gradient", async () => {
    await b("div", [[0],[0]], [["+Inf"],["NaN"]], false);
});
test("div([0], [0.30000001192092896])", async () => {
    await f("div", [[0],[0.30000001192092896]], [[0]]);
});
test("div([0], [0.30000001192092896]) gradient", async () => {
    await b("div", [[0],[0.30000001192092896]], [[3.3333332538604736],[0]], false);
});
test("div([0.30000001192092896], [-0.5])", async () => {
    await f("div", [[0.30000001192092896],[-0.5]], [[-0.6000000238418579]]);
});
test("div([0.30000001192092896], [-0.5]) gradient", async () => {
    await b("div", [[0.30000001192092896],[-0.5]], [[-2],[-1.2000000476837158]], false);
});
test("div([0.30000001192092896], [0])", async () => {
    await f("div", [[0.30000001192092896],[0]], [["+Inf"]]);
});
test("div([0.30000001192092896], [0]) gradient", async () => {
    await b("div", [[0.30000001192092896],[0]], [["+Inf"],["-Inf"]], false);
});
test("div([0.30000001192092896], [0.30000001192092896])", async () => {
    await f("div", [[0.30000001192092896],[0.30000001192092896]], [[1]]);
});
test("div([0.30000001192092896], [0.30000001192092896]) gradient", async () => {
    await b("div", [[0.30000001192092896],[0.30000001192092896]], [[3.3333332538604736],[-3.3333332538604736]], false);
});
test("div_([-0.5], [-0.5])", async () => {
    await f("div_", [[-0.5],[-0.5]], [[1]]);
});
test("div_([-0.5], [0])", async () => {
    await f("div_", [[-0.5],[0]], [["-Inf"]]);
});
test("div_([-0.5], [0.30000001192092896])", async () => {
    await f("div_", [[-0.5],[0.30000001192092896]], [[-1.6666666269302368]]);
});
test("div_([0], [-0.5])", async () => {
    await f("div_", [[0],[-0.5]], [[0]]);
});
test("div_([0], [0])", async () => {
    await f("div_", [[0],[0]], [["NaN"]]);
});
test("div_([0], [0.30000001192092896])", async () => {
    await f("div_", [[0],[0.30000001192092896]], [[0]]);
});
test("div_([0.30000001192092896], [-0.5])", async () => {
    await f("div_", [[0.30000001192092896],[-0.5]], [[-0.6000000238418579]]);
});
test("div_([0.30000001192092896], [0])", async () => {
    await f("div_", [[0.30000001192092896],[0]], [["+Inf"]]);
});
test("div_([0.30000001192092896], [0.30000001192092896])", async () => {
    await f("div_", [[0.30000001192092896],[0.30000001192092896]], [[1]]);
});
test("exp([-2])", async () => {
    await f("exp", [[-2]], [[0.1353352814912796]]);
});
test("exp([-2]) gradient", async () => {
    await b("exp", [[-2]], [[0.1353352814912796]], false);
});
test("exp([-1])", async () => {
    await f("exp", [[-1]], [[0.3678794503211975]]);
});
test("exp([-1]) gradient", async () => {
    await b("exp", [[-1]], [[0.3678794503211975]], false);
});
test("exp([-0.5])", async () => {
    await f("exp", [[-0.5]], [[0.6065306663513184]]);
});
test("exp([-0.5]) gradient", async () => {
    await b("exp", [[-0.5]], [[0.6065306663513184]], false);
});
test("exp([0])", async () => {
    await f("exp", [[0]], [[1]]);
});
test("exp([0]) gradient", async () => {
    await b("exp", [[0]], [[1]], false);
});
test("exp([0.5])", async () => {
    await f("exp", [[0.5]], [[1.6487212181091309]]);
});
test("exp([0.5]) gradient", async () => {
    await b("exp", [[0.5]], [[1.6487212181091309]], false);
});
test("exp([1])", async () => {
    await f("exp", [[1]], [[2.7182817459106445]]);
});
test("exp([1]) gradient", async () => {
    await b("exp", [[1]], [[2.7182817459106445]], false);
});
test("exp([2])", async () => {
    await f("exp", [[2]], [[7.389056205749512]]);
});
test("exp([2]) gradient", async () => {
    await b("exp", [[2]], [[7.389056205749512]], false);
});
test("exp_([-2])", async () => {
    await f("exp_", [[-2]], [[0.1353352814912796]]);
});
test("exp_([-1])", async () => {
    await f("exp_", [[-1]], [[0.3678794503211975]]);
});
test("exp_([-0.5])", async () => {
    await f("exp_", [[-0.5]], [[0.6065306663513184]]);
});
test("exp_([0])", async () => {
    await f("exp_", [[0]], [[1]]);
});
test("exp_([0.5])", async () => {
    await f("exp_", [[0.5]], [[1.6487212181091309]]);
});
test("exp_([1])", async () => {
    await f("exp_", [[1]], [[2.7182817459106445]]);
});
test("exp_([2])", async () => {
    await f("exp_", [[2]], [[7.389056205749512]]);
});
test("exp2([-2])", async () => {
    await f("exp2", [[-2]], [[0.25]]);
});
test("exp2([-2]) gradient", async () => {
    await b("exp2", [[-2]], [[0.1732867956161499]], false);
});
test("exp2([-1])", async () => {
    await f("exp2", [[-1]], [[0.5]]);
});
test("exp2([-1]) gradient", async () => {
    await b("exp2", [[-1]], [[0.3465735912322998]], false);
});
test("exp2([-0.5])", async () => {
    await f("exp2", [[-0.5]], [[0.7071067690849304]]);
});
test("exp2([-0.5]) gradient", async () => {
    await b("exp2", [[-0.5]], [[0.4901290535926819]], false);
});
test("exp2([0])", async () => {
    await f("exp2", [[0]], [[1]]);
});
test("exp2([0]) gradient", async () => {
    await b("exp2", [[0]], [[0.6931471824645996]], false);
});
test("exp2([0.5])", async () => {
    await f("exp2", [[0.5]], [[1.4142135381698608]]);
});
test("exp2([0.5]) gradient", async () => {
    await b("exp2", [[0.5]], [[0.9802581071853638]], false);
});
test("exp2([1])", async () => {
    await f("exp2", [[1]], [[2]]);
});
test("exp2([1]) gradient", async () => {
    await b("exp2", [[1]], [[1.3862943649291992]], false);
});
test("exp2([2])", async () => {
    await f("exp2", [[2]], [[4]]);
});
test("exp2([2]) gradient", async () => {
    await b("exp2", [[2]], [[2.7725887298583984]], false);
});
test("exp2_([-2])", async () => {
    await f("exp2_", [[-2]], [[0.25]]);
});
test("exp2_([-1])", async () => {
    await f("exp2_", [[-1]], [[0.5]]);
});
test("exp2_([-0.5])", async () => {
    await f("exp2_", [[-0.5]], [[0.7071067690849304]]);
});
test("exp2_([0])", async () => {
    await f("exp2_", [[0]], [[1]]);
});
test("exp2_([0.5])", async () => {
    await f("exp2_", [[0.5]], [[1.4142135381698608]]);
});
test("exp2_([1])", async () => {
    await f("exp2_", [[1]], [[2]]);
});
test("exp2_([2])", async () => {
    await f("exp2_", [[2]], [[4]]);
});
test("expm1([-2])", async () => {
    await f("expm1", [[-2]], [[-0.8646647334098816]]);
});
test("expm1([-2]) gradient", async () => {
    await b("expm1", [[-2]], [[0.1353352665901184]], false);
});
test("expm1([-1])", async () => {
    await f("expm1", [[-1]], [[-0.6321205496788025]]);
});
test("expm1([-1]) gradient", async () => {
    await b("expm1", [[-1]], [[0.3678794503211975]], false);
});
test("expm1([-0.5])", async () => {
    await f("expm1", [[-0.5]], [[-0.39346933364868164]]);
});
test("expm1([-0.5]) gradient", async () => {
    await b("expm1", [[-0.5]], [[0.6065306663513184]], false);
});
test("expm1([0])", async () => {
    await f("expm1", [[0]], [[0]]);
});
test("expm1([0]) gradient", async () => {
    await b("expm1", [[0]], [[1]], false);
});
test("expm1([0.5])", async () => {
    await f("expm1", [[0.5]], [[0.6487212777137756]]);
});
test("expm1([0.5]) gradient", async () => {
    await b("expm1", [[0.5]], [[1.6487212181091309]], false);
});
test("expm1([1])", async () => {
    await f("expm1", [[1]], [[1.718281865119934]]);
});
test("expm1([1]) gradient", async () => {
    await b("expm1", [[1]], [[2.7182817459106445]], false);
});
test("expm1([2])", async () => {
    await f("expm1", [[2]], [[6.389056205749512]]);
});
test("expm1([2]) gradient", async () => {
    await b("expm1", [[2]], [[7.389056205749512]], false);
});
test("expm1_([-2])", async () => {
    await f("expm1_", [[-2]], [[-0.8646647334098816]]);
});
test("expm1_([-1])", async () => {
    await f("expm1_", [[-1]], [[-0.6321205496788025]]);
});
test("expm1_([-0.5])", async () => {
    await f("expm1_", [[-0.5]], [[-0.39346933364868164]]);
});
test("expm1_([0])", async () => {
    await f("expm1_", [[0]], [[0]]);
});
test("expm1_([0.5])", async () => {
    await f("expm1_", [[0.5]], [[0.6487212777137756]]);
});
test("expm1_([1])", async () => {
    await f("expm1_", [[1]], [[1.718281865119934]]);
});
test("expm1_([2])", async () => {
    await f("expm1_", [[2]], [[6.389056205749512]]);
});
test("floor([-2])", async () => {
    await f("floor", [[-2]], [[-2]]);
});
test("floor([-2]) gradient", async () => {
    await b("floor", [[-2]], [[0]], false);
});
test("floor([-1])", async () => {
    await f("floor", [[-1]], [[-1]]);
});
test("floor([-1]) gradient", async () => {
    await b("floor", [[-1]], [[0]], false);
});
test("floor([-0.5])", async () => {
    await f("floor", [[-0.5]], [[-1]]);
});
test("floor([-0.5]) gradient", async () => {
    await b("floor", [[-0.5]], [[0]], false);
});
test("floor([0])", async () => {
    await f("floor", [[0]], [[0]]);
});
test("floor([0]) gradient", async () => {
    await b("floor", [[0]], [[0]], false);
});
test("floor([0.5])", async () => {
    await f("floor", [[0.5]], [[0]]);
});
test("floor([0.5]) gradient", async () => {
    await b("floor", [[0.5]], [[0]], false);
});
test("floor([1])", async () => {
    await f("floor", [[1]], [[1]]);
});
test("floor([1]) gradient", async () => {
    await b("floor", [[1]], [[0]], false);
});
test("floor([2])", async () => {
    await f("floor", [[2]], [[2]]);
});
test("floor([2]) gradient", async () => {
    await b("floor", [[2]], [[0]], false);
});
test("floor_([-2])", async () => {
    await f("floor_", [[-2]], [[-2]]);
});
test("floor_([-1])", async () => {
    await f("floor_", [[-1]], [[-1]]);
});
test("floor_([-0.5])", async () => {
    await f("floor_", [[-0.5]], [[-1]]);
});
test("floor_([0])", async () => {
    await f("floor_", [[0]], [[0]]);
});
test("floor_([0.5])", async () => {
    await f("floor_", [[0.5]], [[0]]);
});
test("floor_([1])", async () => {
    await f("floor_", [[1]], [[1]]);
});
test("floor_([2])", async () => {
    await f("floor_", [[2]], [[2]]);
});
test("frac([-2])", async () => {
    await f("frac", [[-2]], [[0]]);
});
test("frac([-2]) gradient", async () => {
    await b("frac", [[-2]], [[1]], false);
});
test("frac([-1])", async () => {
    await f("frac", [[-1]], [[0]]);
});
test("frac([-1]) gradient", async () => {
    await b("frac", [[-1]], [[1]], false);
});
test("frac([-0.5])", async () => {
    await f("frac", [[-0.5]], [[-0.5]]);
});
test("frac([-0.5]) gradient", async () => {
    await b("frac", [[-0.5]], [[1]], false);
});
test("frac([0])", async () => {
    await f("frac", [[0]], [[0]]);
});
test("frac([0]) gradient", async () => {
    await b("frac", [[0]], [[1]], false);
});
test("frac([0.5])", async () => {
    await f("frac", [[0.5]], [[0.5]]);
});
test("frac([0.5]) gradient", async () => {
    await b("frac", [[0.5]], [[1]], false);
});
test("frac([1])", async () => {
    await f("frac", [[1]], [[0]]);
});
test("frac([1]) gradient", async () => {
    await b("frac", [[1]], [[1]], false);
});
test("frac([2])", async () => {
    await f("frac", [[2]], [[0]]);
});
test("frac([2]) gradient", async () => {
    await b("frac", [[2]], [[1]], false);
});
test("frac_([-2])", async () => {
    await f("frac_", [[-2]], [[0]]);
});
test("frac_([-1])", async () => {
    await f("frac_", [[-1]], [[0]]);
});
test("frac_([-0.5])", async () => {
    await f("frac_", [[-0.5]], [[-0.5]]);
});
test("frac_([0])", async () => {
    await f("frac_", [[0]], [[0]]);
});
test("frac_([0.5])", async () => {
    await f("frac_", [[0.5]], [[0.5]]);
});
test("frac_([1])", async () => {
    await f("frac_", [[1]], [[0]]);
});
test("frac_([2])", async () => {
    await f("frac_", [[2]], [[0]]);
});
test("hypot([-0.5], [-0.5])", async () => {
    await f("hypot", [[-0.5],[-0.5]], [[0.7071067690849304]]);
});
test("hypot([-0.5], [-0.5]) gradient", async () => {
    await b("hypot", [[-0.5],[-0.5]], [[-0.7071067690849304],[-0.7071067690849304]], false);
});
test("hypot([-0.5], [0])", async () => {
    await f("hypot", [[-0.5],[0]], [[0.5]]);
});
test("hypot([-0.5], [0]) gradient", async () => {
    await b("hypot", [[-0.5],[0]], [[-1],[0]], false);
});
test("hypot([-0.5], [0.30000001192092896])", async () => {
    await f("hypot", [[-0.5],[0.30000001192092896]], [[0.5830951929092407]]);
});
test("hypot([-0.5], [0.30000001192092896]) gradient", async () => {
    await b("hypot", [[-0.5],[0.30000001192092896]], [[-0.8574929237365723],[0.5144957900047302]], false);
});
test("hypot([0], [-0.5])", async () => {
    await f("hypot", [[0],[-0.5]], [[0.5]]);
});
test("hypot([0], [-0.5]) gradient", async () => {
    await b("hypot", [[0],[-0.5]], [[0],[-1]], false);
});
test("hypot([0], [0])", async () => {
    await f("hypot", [[0],[0]], [[0]]);
});
test("hypot([0], [0]) gradient", async () => {
    await b("hypot", [[0],[0]], [["NaN"],["NaN"]], false);
});
test("hypot([0], [0.30000001192092896])", async () => {
    await f("hypot", [[0],[0.30000001192092896]], [[0.30000001192092896]]);
});
test("hypot([0], [0.30000001192092896]) gradient", async () => {
    await b("hypot", [[0],[0.30000001192092896]], [[0],[1]], false);
});
test("hypot([0.30000001192092896], [-0.5])", async () => {
    await f("hypot", [[0.30000001192092896],[-0.5]], [[0.5830951929092407]]);
});
test("hypot([0.30000001192092896], [-0.5]) gradient", async () => {
    await b("hypot", [[0.30000001192092896],[-0.5]], [[0.5144957900047302],[-0.8574929237365723]], false);
});
test("hypot([0.30000001192092896], [0])", async () => {
    await f("hypot", [[0.30000001192092896],[0]], [[0.30000001192092896]]);
});
test("hypot([0.30000001192092896], [0]) gradient", async () => {
    await b("hypot", [[0.30000001192092896],[0]], [[1],[0]], false);
});
test("hypot([0.30000001192092896], [0.30000001192092896])", async () => {
    await f("hypot", [[0.30000001192092896],[0.30000001192092896]], [[0.4242640733718872]]);
});
test("hypot([0.30000001192092896], [0.30000001192092896]) gradient", async () => {
    await b("hypot", [[0.30000001192092896],[0.30000001192092896]], [[0.7071068286895752],[0.7071068286895752]], false);
});
test("hypot_([-0.5], [-0.5])", async () => {
    await f("hypot_", [[-0.5],[-0.5]], [[0.7071067690849304]]);
});
test("hypot_([-0.5], [0])", async () => {
    await f("hypot_", [[-0.5],[0]], [[0.5]]);
});
test("hypot_([-0.5], [0.30000001192092896])", async () => {
    await f("hypot_", [[-0.5],[0.30000001192092896]], [[0.5830951929092407]]);
});
test("hypot_([0], [-0.5])", async () => {
    await f("hypot_", [[0],[-0.5]], [[0.5]]);
});
test("hypot_([0], [0])", async () => {
    await f("hypot_", [[0],[0]], [[0]]);
});
test("hypot_([0], [0.30000001192092896])", async () => {
    await f("hypot_", [[0],[0.30000001192092896]], [[0.30000001192092896]]);
});
test("hypot_([0.30000001192092896], [-0.5])", async () => {
    await f("hypot_", [[0.30000001192092896],[-0.5]], [[0.5830951929092407]]);
});
test("hypot_([0.30000001192092896], [0])", async () => {
    await f("hypot_", [[0.30000001192092896],[0]], [[0.30000001192092896]]);
});
test("hypot_([0.30000001192092896], [0.30000001192092896])", async () => {
    await f("hypot_", [[0.30000001192092896],[0.30000001192092896]], [[0.4242640733718872]]);
});
test("ldexp([-0.5], [-0.5])", async () => {
    await f("ldexp", [[-0.5],[-0.5]], [[-0.3535533845424652]]);
});
test("ldexp([-0.5], [-0.5]) gradient", async () => {
    await b("ldexp", [[-0.5],[-0.5]], [[0.7071067690849304],[-0.24506452679634094]], false);
});
test("ldexp([-0.5], [0])", async () => {
    await f("ldexp", [[-0.5],[0]], [[-0.5]]);
});
test("ldexp([-0.5], [0]) gradient", async () => {
    await b("ldexp", [[-0.5],[0]], [[1],[-0.3465735912322998]], false);
});
test("ldexp([-0.5], [0.30000001192092896])", async () => {
    await f("ldexp", [[-0.5],[0.30000001192092896]], [[-0.6155722141265869]]);
});
test("ldexp([-0.5], [0.30000001192092896]) gradient", async () => {
    await b("ldexp", [[-0.5],[0.30000001192092896]], [[1.2311444282531738],[-0.42668214440345764]], false);
});
test("ldexp([0], [-0.5])", async () => {
    await f("ldexp", [[0],[-0.5]], [[0]]);
});
test("ldexp([0], [-0.5]) gradient", async () => {
    await b("ldexp", [[0],[-0.5]], [[0.7071067690849304],[0]], false);
});
test("ldexp([0], [0])", async () => {
    await f("ldexp", [[0],[0]], [[0]]);
});
test("ldexp([0], [0]) gradient", async () => {
    await b("ldexp", [[0],[0]], [[1],[0]], false);
});
test("ldexp([0], [0.30000001192092896])", async () => {
    await f("ldexp", [[0],[0.30000001192092896]], [[0]]);
});
test("ldexp([0], [0.30000001192092896]) gradient", async () => {
    await b("ldexp", [[0],[0.30000001192092896]], [[1.2311444282531738],[0]], false);
});
test("ldexp([0.30000001192092896], [-0.5])", async () => {
    await f("ldexp", [[0.30000001192092896],[-0.5]], [[0.2121320366859436]]);
});
test("ldexp([0.30000001192092896], [-0.5]) gradient", async () => {
    await b("ldexp", [[0.30000001192092896],[-0.5]], [[0.7071067690849304],[0.14703872799873352]], false);
});
test("ldexp([0.30000001192092896], [0])", async () => {
    await f("ldexp", [[0.30000001192092896],[0]], [[0.30000001192092896]]);
});
test("ldexp([0.30000001192092896], [0]) gradient", async () => {
    await b("ldexp", [[0.30000001192092896],[0]], [[1],[0.20794416964054108]], false);
});
test("ldexp([0.30000001192092896], [0.30000001192092896])", async () => {
    await f("ldexp", [[0.30000001192092896],[0.30000001192092896]], [[0.3693433403968811]]);
});
test("ldexp([0.30000001192092896], [0.30000001192092896]) gradient", async () => {
    await b("ldexp", [[0.30000001192092896],[0.30000001192092896]], [[1.2311444282531738],[0.2560093104839325]], false);
});
test("ldexp_([-0.5], [-0.5])", async () => {
    await f("ldexp_", [[-0.5],[-0.5]], [[-0.3535533845424652]]);
});
test("ldexp_([-0.5], [0])", async () => {
    await f("ldexp_", [[-0.5],[0]], [[-0.5]]);
});
test("ldexp_([-0.5], [0.30000001192092896])", async () => {
    await f("ldexp_", [[-0.5],[0.30000001192092896]], [[-0.6155722141265869]]);
});
test("ldexp_([0], [-0.5])", async () => {
    await f("ldexp_", [[0],[-0.5]], [[0]]);
});
test("ldexp_([0], [0])", async () => {
    await f("ldexp_", [[0],[0]], [[0]]);
});
test("ldexp_([0], [0.30000001192092896])", async () => {
    await f("ldexp_", [[0],[0.30000001192092896]], [[0]]);
});
test("ldexp_([0.30000001192092896], [-0.5])", async () => {
    await f("ldexp_", [[0.30000001192092896],[-0.5]], [[0.2121320366859436]]);
});
test("ldexp_([0.30000001192092896], [0])", async () => {
    await f("ldexp_", [[0.30000001192092896],[0]], [[0.30000001192092896]]);
});
test("ldexp_([0.30000001192092896], [0.30000001192092896])", async () => {
    await f("ldexp_", [[0.30000001192092896],[0.30000001192092896]], [[0.3693433403968811]]);
});
test("log([-2])", async () => {
    await f("log", [[-2]], [["NaN"]]);
});
test("log([-2]) gradient", async () => {
    await b("log", [[-2]], [[-0.5]], false);
});
test("log([-1])", async () => {
    await f("log", [[-1]], [["NaN"]]);
});
test("log([-1]) gradient", async () => {
    await b("log", [[-1]], [[-1]], false);
});
test("log([-0.5])", async () => {
    await f("log", [[-0.5]], [["NaN"]]);
});
test("log([-0.5]) gradient", async () => {
    await b("log", [[-0.5]], [[-2]], false);
});
test("log([0])", async () => {
    await f("log", [[0]], [["-Inf"]]);
});
test("log([0]) gradient", async () => {
    await b("log", [[0]], [["+Inf"]], false);
});
test("log([0.5])", async () => {
    await f("log", [[0.5]], [[-0.6931471824645996]]);
});
test("log([0.5]) gradient", async () => {
    await b("log", [[0.5]], [[2]], false);
});
test("log([1])", async () => {
    await f("log", [[1]], [[0]]);
});
test("log([1]) gradient", async () => {
    await b("log", [[1]], [[1]], false);
});
test("log([2])", async () => {
    await f("log", [[2]], [[0.6931471824645996]]);
});
test("log([2]) gradient", async () => {
    await b("log", [[2]], [[0.5]], false);
});
test("log_([-2])", async () => {
    await f("log_", [[-2]], [["NaN"]]);
});
test("log_([-1])", async () => {
    await f("log_", [[-1]], [["NaN"]]);
});
test("log_([-0.5])", async () => {
    await f("log_", [[-0.5]], [["NaN"]]);
});
test("log_([0])", async () => {
    await f("log_", [[0]], [["-Inf"]]);
});
test("log_([0.5])", async () => {
    await f("log_", [[0.5]], [[-0.6931471824645996]]);
});
test("log_([1])", async () => {
    await f("log_", [[1]], [[0]]);
});
test("log_([2])", async () => {
    await f("log_", [[2]], [[0.6931471824645996]]);
});
test("log10([-2])", async () => {
    await f("log10", [[-2]], [["NaN"]]);
});
test("log10([-2]) gradient", async () => {
    await b("log10", [[-2]], [[-0.21714723110198975]], false);
});
test("log10([-1])", async () => {
    await f("log10", [[-1]], [["NaN"]]);
});
test("log10([-1]) gradient", async () => {
    await b("log10", [[-1]], [[-0.4342944622039795]], false);
});
test("log10([-0.5])", async () => {
    await f("log10", [[-0.5]], [["NaN"]]);
});
test("log10([-0.5]) gradient", async () => {
    await b("log10", [[-0.5]], [[-0.868588924407959]], false);
});
test("log10([0])", async () => {
    await f("log10", [[0]], [["-Inf"]]);
});
test("log10([0]) gradient", async () => {
    await b("log10", [[0]], [["+Inf"]], false);
});
test("log10([0.5])", async () => {
    await f("log10", [[0.5]], [[-0.3010300099849701]]);
});
test("log10([0.5]) gradient", async () => {
    await b("log10", [[0.5]], [[0.868588924407959]], false);
});
test("log10([1])", async () => {
    await f("log10", [[1]], [[0]]);
});
test("log10([1]) gradient", async () => {
    await b("log10", [[1]], [[0.4342944622039795]], false);
});
test("log10([2])", async () => {
    await f("log10", [[2]], [[0.3010300099849701]]);
});
test("log10([2]) gradient", async () => {
    await b("log10", [[2]], [[0.21714723110198975]], false);
});
test("log10_([-2])", async () => {
    await f("log10_", [[-2]], [["NaN"]]);
});
test("log10_([-1])", async () => {
    await f("log10_", [[-1]], [["NaN"]]);
});
test("log10_([-0.5])", async () => {
    await f("log10_", [[-0.5]], [["NaN"]]);
});
test("log10_([0])", async () => {
    await f("log10_", [[0]], [["-Inf"]]);
});
test("log10_([0.5])", async () => {
    await f("log10_", [[0.5]], [[-0.3010300099849701]]);
});
test("log10_([1])", async () => {
    await f("log10_", [[1]], [[0]]);
});
test("log10_([2])", async () => {
    await f("log10_", [[2]], [[0.3010300099849701]]);
});
test("log1p([-2])", async () => {
    await f("log1p", [[-2]], [["NaN"]]);
});
test("log1p([-2]) gradient", async () => {
    await b("log1p", [[-2]], [[-1]], false);
});
test("log1p([-1])", async () => {
    await f("log1p", [[-1]], [["-Inf"]]);
});
test("log1p([-1]) gradient", async () => {
    await b("log1p", [[-1]], [["+Inf"]], false);
});
test("log1p([-0.5])", async () => {
    await f("log1p", [[-0.5]], [[-0.6931471824645996]]);
});
test("log1p([-0.5]) gradient", async () => {
    await b("log1p", [[-0.5]], [[2]], false);
});
test("log1p([0])", async () => {
    await f("log1p", [[0]], [[0]]);
});
test("log1p([0]) gradient", async () => {
    await b("log1p", [[0]], [[1]], false);
});
test("log1p([0.5])", async () => {
    await f("log1p", [[0.5]], [[0.40546509623527527]]);
});
test("log1p([0.5]) gradient", async () => {
    await b("log1p", [[0.5]], [[0.6666666865348816]], false);
});
test("log1p([1])", async () => {
    await f("log1p", [[1]], [[0.6931471824645996]]);
});
test("log1p([1]) gradient", async () => {
    await b("log1p", [[1]], [[0.5]], false);
});
test("log1p([2])", async () => {
    await f("log1p", [[2]], [[1.0986123085021973]]);
});
test("log1p([2]) gradient", async () => {
    await b("log1p", [[2]], [[0.3333333432674408]], false);
});
test("log1p_([-2])", async () => {
    await f("log1p_", [[-2]], [["NaN"]]);
});
test("log1p_([-1])", async () => {
    await f("log1p_", [[-1]], [["-Inf"]]);
});
test("log1p_([-0.5])", async () => {
    await f("log1p_", [[-0.5]], [[-0.6931471824645996]]);
});
test("log1p_([0])", async () => {
    await f("log1p_", [[0]], [[0]]);
});
test("log1p_([0.5])", async () => {
    await f("log1p_", [[0.5]], [[0.40546509623527527]]);
});
test("log1p_([1])", async () => {
    await f("log1p_", [[1]], [[0.6931471824645996]]);
});
test("log1p_([2])", async () => {
    await f("log1p_", [[2]], [[1.0986123085021973]]);
});
test("log2([-2])", async () => {
    await f("log2", [[-2]], [["NaN"]]);
});
test("log2([-2]) gradient", async () => {
    await b("log2", [[-2]], [[-0.7213475108146667]], false);
});
test("log2([-1])", async () => {
    await f("log2", [[-1]], [["NaN"]]);
});
test("log2([-1]) gradient", async () => {
    await b("log2", [[-1]], [[-1.4426950216293335]], false);
});
test("log2([-0.5])", async () => {
    await f("log2", [[-0.5]], [["NaN"]]);
});
test("log2([-0.5]) gradient", async () => {
    await b("log2", [[-0.5]], [[-2.885390043258667]], false);
});
test("log2([0])", async () => {
    await f("log2", [[0]], [["-Inf"]]);
});
test("log2([0]) gradient", async () => {
    await b("log2", [[0]], [["+Inf"]], false);
});
test("log2([0.5])", async () => {
    await f("log2", [[0.5]], [[-1]]);
});
test("log2([0.5]) gradient", async () => {
    await b("log2", [[0.5]], [[2.885390043258667]], false);
});
test("log2([1])", async () => {
    await f("log2", [[1]], [[0]]);
});
test("log2([1]) gradient", async () => {
    await b("log2", [[1]], [[1.4426950216293335]], false);
});
test("log2([2])", async () => {
    await f("log2", [[2]], [[1]]);
});
test("log2([2]) gradient", async () => {
    await b("log2", [[2]], [[0.7213475108146667]], false);
});
test("log2_([-2])", async () => {
    await f("log2_", [[-2]], [["NaN"]]);
});
test("log2_([-1])", async () => {
    await f("log2_", [[-1]], [["NaN"]]);
});
test("log2_([-0.5])", async () => {
    await f("log2_", [[-0.5]], [["NaN"]]);
});
test("log2_([0])", async () => {
    await f("log2_", [[0]], [["-Inf"]]);
});
test("log2_([0.5])", async () => {
    await f("log2_", [[0.5]], [[-1]]);
});
test("log2_([1])", async () => {
    await f("log2_", [[1]], [[0]]);
});
test("log2_([2])", async () => {
    await f("log2_", [[2]], [[1]]);
});
test("logaddexp([-0.5], [-0.5])", async () => {
    await f("logaddexp", [[-0.5],[-0.5]], [[0.1931471824645996]]);
});
test("logaddexp([-0.5], [-0.5]) gradient", async () => {
    await b("logaddexp", [[-0.5],[-0.5]], [[0.5],[0.5]], false);
});
test("logaddexp([-0.5], [0])", async () => {
    await f("logaddexp", [[-0.5],[0]], [[0.4740769863128662]]);
});
test("logaddexp([-0.5], [0]) gradient", async () => {
    await b("logaddexp", [[-0.5],[0]], [[0.3775406777858734],[0.622459352016449]], false);
});
test("logaddexp([-0.5], [0.30000001192092896])", async () => {
    await f("logaddexp", [[-0.5],[0.30000001192092896]], [[0.6711006760597229]]);
});
test("logaddexp([-0.5], [0.30000001192092896]) gradient", async () => {
    await b("logaddexp", [[-0.5],[0.30000001192092896]], [[0.31002551317214966],[0.6899744868278503]], false);
});
test("logaddexp([0], [-0.5])", async () => {
    await f("logaddexp", [[0],[-0.5]], [[0.4740769863128662]]);
});
test("logaddexp([0], [-0.5]) gradient", async () => {
    await b("logaddexp", [[0],[-0.5]], [[0.622459352016449],[0.3775406777858734]], false);
});
test("logaddexp([0], [0])", async () => {
    await f("logaddexp", [[0],[0]], [[0.6931471824645996]]);
});
test("logaddexp([0], [0]) gradient", async () => {
    await b("logaddexp", [[0],[0]], [[0.5],[0.5]], false);
});
test("logaddexp([0], [0.30000001192092896])", async () => {
    await f("logaddexp", [[0],[0.30000001192092896]], [[0.8543552756309509]]);
});
test("logaddexp([0], [0.30000001192092896]) gradient", async () => {
    await b("logaddexp", [[0],[0.30000001192092896]], [[0.4255574941635132],[0.5744425058364868]], false);
});
test("logaddexp([0.30000001192092896], [-0.5])", async () => {
    await f("logaddexp", [[0.30000001192092896],[-0.5]], [[0.6711006760597229]]);
});
test("logaddexp([0.30000001192092896], [-0.5]) gradient", async () => {
    await b("logaddexp", [[0.30000001192092896],[-0.5]], [[0.6899744868278503],[0.31002551317214966]], false);
});
test("logaddexp([0.30000001192092896], [0])", async () => {
    await f("logaddexp", [[0.30000001192092896],[0]], [[0.8543552756309509]]);
});
test("logaddexp([0.30000001192092896], [0]) gradient", async () => {
    await b("logaddexp", [[0.30000001192092896],[0]], [[0.5744425058364868],[0.4255574941635132]], false);
});
test("logaddexp([0.30000001192092896], [0.30000001192092896])", async () => {
    await f("logaddexp", [[0.30000001192092896],[0.30000001192092896]], [[0.9931471943855286]]);
});
test("logaddexp([0.30000001192092896], [0.30000001192092896]) gradient", async () => {
    await b("logaddexp", [[0.30000001192092896],[0.30000001192092896]], [[0.5],[0.5]], false);
});
test("logaddexp2([-0.5], [-0.5])", async () => {
    await f("logaddexp2", [[-0.5],[-0.5]], [[0.5]]);
});
test("logaddexp2([-0.5], [-0.5]) gradient", async () => {
    await b("logaddexp2", [[-0.5],[-0.5]], [[0.5],[0.5]], false);
});
test("logaddexp2([-0.5], [0])", async () => {
    await f("logaddexp2", [[-0.5],[0]], [[0.7715532779693604]]);
});
test("logaddexp2([-0.5], [0]) gradient", async () => {
    await b("logaddexp2", [[-0.5],[0]], [[0.41421353816986084],[0.5857864022254944]], false);
});
test("logaddexp2([-0.5], [0.30000001192092896])", async () => {
    await f("logaddexp2", [[-0.5],[0.30000001192092896]], [[0.9547555446624756]]);
});
test("logaddexp2([-0.5], [0.30000001192092896]) gradient", async () => {
    await b("logaddexp2", [[-0.5],[0.30000001192092896]], [[0.3648168742656708],[0.6351830959320068]], false);
});
test("logaddexp2([0], [-0.5])", async () => {
    await f("logaddexp2", [[0],[-0.5]], [[0.7715532779693604]]);
});
test("logaddexp2([0], [-0.5]) gradient", async () => {
    await b("logaddexp2", [[0],[-0.5]], [[0.5857864022254944],[0.41421353816986084]], false);
});
test("logaddexp2([0], [0])", async () => {
    await f("logaddexp2", [[0],[0]], [[1]]);
});
test("logaddexp2([0], [0]) gradient", async () => {
    await b("logaddexp2", [[0],[0]], [[0.5],[0.5]], false);
});
test("logaddexp2([0], [0.30000001192092896])", async () => {
    await f("logaddexp2", [[0],[0.30000001192092896]], [[1.1577839851379395]]);
});
test("logaddexp2([0], [0.30000001192092896]) gradient", async () => {
    await b("logaddexp2", [[0],[0.30000001192092896]], [[0.4482004642486572],[0.5517995357513428]], false);
});
test("logaddexp2([0.30000001192092896], [-0.5])", async () => {
    await f("logaddexp2", [[0.30000001192092896],[-0.5]], [[0.9547555446624756]]);
});
test("logaddexp2([0.30000001192092896], [-0.5]) gradient", async () => {
    await b("logaddexp2", [[0.30000001192092896],[-0.5]], [[0.6351830959320068],[0.3648168742656708]], false);
});
test("logaddexp2([0.30000001192092896], [0])", async () => {
    await f("logaddexp2", [[0.30000001192092896],[0]], [[1.1577839851379395]]);
});
test("logaddexp2([0.30000001192092896], [0]) gradient", async () => {
    await b("logaddexp2", [[0.30000001192092896],[0]], [[0.5517995357513428],[0.4482004642486572]], false);
});
test("logaddexp2([0.30000001192092896], [0.30000001192092896])", async () => {
    await f("logaddexp2", [[0.30000001192092896],[0.30000001192092896]], [[1.2999999523162842]]);
});
test("logaddexp2([0.30000001192092896], [0.30000001192092896]) gradient", async () => {
    await b("logaddexp2", [[0.30000001192092896],[0.30000001192092896]], [[0.5],[0.5]], false);
});
test("mul([-0.5], -0.5)", async () => {
    await f("mul", [[-0.5],-0.5], [[0.25]]);
});
test("mul([-0.5], -0.5) gradient", async () => {
    await b("mul", [[-0.5],-0.5], [[-0.5],0], false);
});
test("mul([-0.5], [0])", async () => {
    await f("mul", [[-0.5],[0]], [[0]]);
});
test("mul([-0.5], [0]) gradient", async () => {
    await b("mul", [[-0.5],[0]], [[0],[-0.5]], false);
});
test("mul([-0.5], [0.30000001192092896])", async () => {
    await f("mul", [[-0.5],[0.30000001192092896]], [[-0.15000000596046448]]);
});
test("mul([-0.5], [0.30000001192092896]) gradient", async () => {
    await b("mul", [[-0.5],[0.30000001192092896]], [[0.30000001192092896],[-0.5]], false);
});
test("mul([0], [-0.5])", async () => {
    await f("mul", [[0],[-0.5]], [[0]]);
});
test("mul([0], [-0.5]) gradient", async () => {
    await b("mul", [[0],[-0.5]], [[-0.5],[0]], false);
});
test("mul([0], [0])", async () => {
    await f("mul", [[0],[0]], [[0]]);
});
test("mul([0], [0]) gradient", async () => {
    await b("mul", [[0],[0]], [[0],[0]], false);
});
test("mul([0], [0.30000001192092896])", async () => {
    await f("mul", [[0],[0.30000001192092896]], [[0]]);
});
test("mul([0], [0.30000001192092896]) gradient", async () => {
    await b("mul", [[0],[0.30000001192092896]], [[0.30000001192092896],[0]], false);
});
test("mul([0.30000001192092896], [-0.5])", async () => {
    await f("mul", [[0.30000001192092896],[-0.5]], [[-0.15000000596046448]]);
});
test("mul([0.30000001192092896], [-0.5]) gradient", async () => {
    await b("mul", [[0.30000001192092896],[-0.5]], [[-0.5],[0.30000001192092896]], false);
});
test("mul([0.30000001192092896], [0])", async () => {
    await f("mul", [[0.30000001192092896],[0]], [[0]]);
});
test("mul([0.30000001192092896], [0]) gradient", async () => {
    await b("mul", [[0.30000001192092896],[0]], [[0],[0.30000001192092896]], false);
});
test("mul([0.30000001192092896], [0.30000001192092896])", async () => {
    await f("mul", [[0.30000001192092896],[0.30000001192092896]], [[0.09000000357627869]]);
});
test("mul([0.30000001192092896], [0.30000001192092896]) gradient", async () => {
    await b("mul", [[0.30000001192092896],[0.30000001192092896]], [[0.30000001192092896],[0.30000001192092896]], false);
});
test("mul_([-0.5], [-0.5])", async () => {
    await f("mul_", [[-0.5],[-0.5]], [[0.25]]);
});
test("mul_([-0.5], [0])", async () => {
    await f("mul_", [[-0.5],[0]], [[0]]);
});
test("mul_([-0.5], [0.30000001192092896])", async () => {
    await f("mul_", [[-0.5],[0.30000001192092896]], [[-0.15000000596046448]]);
});
test("mul_([0], [-0.5])", async () => {
    await f("mul_", [[0],[-0.5]], [[0]]);
});
test("mul_([0], [0])", async () => {
    await f("mul_", [[0],[0]], [[0]]);
});
test("mul_([0], [0.30000001192092896])", async () => {
    await f("mul_", [[0],[0.30000001192092896]], [[0]]);
});
test("mul_([0.30000001192092896], [-0.5])", async () => {
    await f("mul_", [[0.30000001192092896],[-0.5]], [[-0.15000000596046448]]);
});
test("mul_([0.30000001192092896], [0])", async () => {
    await f("mul_", [[0.30000001192092896],[0]], [[0]]);
});
test("mul_([0.30000001192092896], [0.30000001192092896])", async () => {
    await f("mul_", [[0.30000001192092896],[0.30000001192092896]], [[0.09000000357627869]]);
});
test("neg([-2])", async () => {
    await f("neg", [[-2]], [[2]]);
});
test("neg([-2]) gradient", async () => {
    await b("neg", [[-2]], [[-1]], false);
});
test("neg([-1])", async () => {
    await f("neg", [[-1]], [[1]]);
});
test("neg([-1]) gradient", async () => {
    await b("neg", [[-1]], [[-1]], false);
});
test("neg([-0.5])", async () => {
    await f("neg", [[-0.5]], [[0.5]]);
});
test("neg([-0.5]) gradient", async () => {
    await b("neg", [[-0.5]], [[-1]], false);
});
test("neg([0])", async () => {
    await f("neg", [[0]], [[0]]);
});
test("neg([0]) gradient", async () => {
    await b("neg", [[0]], [[-1]], false);
});
test("neg([0.5])", async () => {
    await f("neg", [[0.5]], [[-0.5]]);
});
test("neg([0.5]) gradient", async () => {
    await b("neg", [[0.5]], [[-1]], false);
});
test("neg([1])", async () => {
    await f("neg", [[1]], [[-1]]);
});
test("neg([1]) gradient", async () => {
    await b("neg", [[1]], [[-1]], false);
});
test("neg([2])", async () => {
    await f("neg", [[2]], [[-2]]);
});
test("neg([2]) gradient", async () => {
    await b("neg", [[2]], [[-1]], false);
});
test("neg_([-2])", async () => {
    await f("neg_", [[-2]], [[2]]);
});
test("neg_([-1])", async () => {
    await f("neg_", [[-1]], [[1]]);
});
test("neg_([-0.5])", async () => {
    await f("neg_", [[-0.5]], [[0.5]]);
});
test("neg_([0])", async () => {
    await f("neg_", [[0]], [[0]]);
});
test("neg_([0.5])", async () => {
    await f("neg_", [[0.5]], [[-0.5]]);
});
test("neg_([1])", async () => {
    await f("neg_", [[1]], [[-1]]);
});
test("neg_([2])", async () => {
    await f("neg_", [[2]], [[-2]]);
});
test("positive([-2])", async () => {
    await f("positive", [[-2]], [[-2]]);
});
test("positive([-2]) gradient", async () => {
    await b("positive", [[-2]], [[1]], false);
});
test("positive([-1])", async () => {
    await f("positive", [[-1]], [[-1]]);
});
test("positive([-1]) gradient", async () => {
    await b("positive", [[-1]], [[1]], false);
});
test("positive([-0.5])", async () => {
    await f("positive", [[-0.5]], [[-0.5]]);
});
test("positive([-0.5]) gradient", async () => {
    await b("positive", [[-0.5]], [[1]], false);
});
test("positive([0])", async () => {
    await f("positive", [[0]], [[0]]);
});
test("positive([0]) gradient", async () => {
    await b("positive", [[0]], [[1]], false);
});
test("positive([0.5])", async () => {
    await f("positive", [[0.5]], [[0.5]]);
});
test("positive([0.5]) gradient", async () => {
    await b("positive", [[0.5]], [[1]], false);
});
test("positive([1])", async () => {
    await f("positive", [[1]], [[1]]);
});
test("positive([1]) gradient", async () => {
    await b("positive", [[1]], [[1]], false);
});
test("positive([2])", async () => {
    await f("positive", [[2]], [[2]]);
});
test("positive([2]) gradient", async () => {
    await b("positive", [[2]], [[1]], false);
});
test("pow([-0.5], -0.5)", async () => {
    await f("pow", [[-0.5],-0.5], [["NaN"]]);
});
test("pow([-0.5], -0.5) gradient", async () => {
    await b("pow", [[-0.5],-0.5], [["NaN"],0], false);
});
test("pow([-0.5], [0])", async () => {
    await f("pow", [[-0.5],[0]], [[1]]);
});
test("pow([-0.5], [0]) gradient", async () => {
    await b("pow", [[-0.5],[0]], [[0],["NaN"]], false);
});
test("pow([-0.5], [0.30000001192092896])", async () => {
    await f("pow", [[-0.5],[0.30000001192092896]], [["NaN"]]);
});
test("pow([-0.5], [0.30000001192092896]) gradient", async () => {
    await b("pow", [[-0.5],[0.30000001192092896]], [["NaN"],["NaN"]], false);
});
test("pow([0], [-0.5])", async () => {
    await f("pow", [[0],[-0.5]], [["+Inf"]]);
});
test("pow([0], [-0.5]) gradient", async () => {
    await b("pow", [[0],[-0.5]], [["-Inf"],["-Inf"]], false);
});
test("pow([0], [0])", async () => {
    await f("pow", [[0],[0]], [[1]]);
});
test("pow([0], [0]) gradient", async () => {
    await b("pow", [[0],[0]], [[0],[0]], false);
});
test("pow([0], [0.30000001192092896])", async () => {
    await f("pow", [[0],[0.30000001192092896]], [[0]]);
});
test("pow([0], [0.30000001192092896]) gradient", async () => {
    await b("pow", [[0],[0.30000001192092896]], [["+Inf"],[0]], false);
});
test("pow([0.30000001192092896], [-0.5])", async () => {
    await f("pow", [[0.30000001192092896],[-0.5]], [[1.8257417678833008]]);
});
test("pow([0.30000001192092896], [-0.5]) gradient", async () => {
    await b("pow", [[0.30000001192092896],[-0.5]], [[-3.042902946472168],[-2.198143482208252]], false);
});
test("pow([0.30000001192092896], [0])", async () => {
    await f("pow", [[0.30000001192092896],[0]], [[1]]);
});
test("pow([0.30000001192092896], [0]) gradient", async () => {
    await b("pow", [[0.30000001192092896],[0]], [[0],[-1.2039728164672852]], false);
});
test("pow([0.30000001192092896], [0.30000001192092896])", async () => {
    await f("pow", [[0.30000001192092896],[0.30000001192092896]], [[0.696845293045044]]);
});
test("pow([0.30000001192092896], [0.30000001192092896]) gradient", async () => {
    await b("pow", [[0.30000001192092896],[0.30000001192092896]], [[0.696845293045044],[-0.8389827609062195]], false);
});
test("pow([0], [1])", async () => {
    await f("pow", [[0],[1]], [[0]]);
});
test("pow([0], [1]) gradient", async () => {
    await b("pow", [[0],[1]], [[1],[0]], false);
});
test("pow([0], [2])", async () => {
    await f("pow", [[0],[2]], [[0]]);
});
test("pow([0], [2]) gradient", async () => {
    await b("pow", [[0],[2]], [[0],[0]], false);
});
test("pow([0], [-1])", async () => {
    await f("pow", [[0],[-1]], [["+Inf"]]);
});
test("pow([0], [-1]) gradient", async () => {
    await b("pow", [[0],[-1]], [["-Inf"],["-Inf"]], false);
});
test("pow([-2], [3])", async () => {
    await f("pow", [[-2],[3]], [[-8]]);
});
test("pow([-2], [3]) gradient", async () => {
    await b("pow", [[-2],[3]], [[12],["NaN"]], false);
});
test("pow([-2], [0])", async () => {
    await f("pow", [[-2],[0]], [[1]]);
});
test("pow([-2], [0]) gradient", async () => {
    await b("pow", [[-2],[0]], [[0],["NaN"]], false);
});
test("pow([-2], [0.5])", async () => {
    await f("pow", [[-2],[0.5]], [["NaN"]]);
});
test("pow([-2], [0.5]) gradient", async () => {
    await b("pow", [[-2],[0.5]], [["NaN"],["NaN"]], false);
});
test("pow([2], [0])", async () => {
    await f("pow", [[2],[0]], [[1]]);
});
test("pow([2], [0]) gradient", async () => {
    await b("pow", [[2],[0]], [[0],[0.6931471824645996]], false);
});
test("pow_([-0.5], [-0.5])", async () => {
    await f("pow_", [[-0.5],[-0.5]], [["NaN"]]);
});
test("pow_([-0.5], [0])", async () => {
    await f("pow_", [[-0.5],[0]], [[1]]);
});
test("pow_([-0.5], [0.30000001192092896])", async () => {
    await f("pow_", [[-0.5],[0.30000001192092896]], [["NaN"]]);
});
test("pow_([0], [-0.5])", async () => {
    await f("pow_", [[0],[-0.5]], [["+Inf"]]);
});
test("pow_([0], [0])", async () => {
    await f("pow_", [[0],[0]], [[1]]);
});
test("pow_([0], [0.30000001192092896])", async () => {
    await f("pow_", [[0],[0.30000001192092896]], [[0]]);
});
test("pow_([0.30000001192092896], [-0.5])", async () => {
    await f("pow_", [[0.30000001192092896],[-0.5]], [[1.8257417678833008]]);
});
test("pow_([0.30000001192092896], [0])", async () => {
    await f("pow_", [[0.30000001192092896],[0]], [[1]]);
});
test("pow_([0.30000001192092896], [0.30000001192092896])", async () => {
    await f("pow_", [[0.30000001192092896],[0.30000001192092896]], [[0.696845293045044]]);
});
test("pow_([0], [1])", async () => {
    await f("pow_", [[0],[1]], [[0]]);
});
test("pow_([0], [2])", async () => {
    await f("pow_", [[0],[2]], [[0]]);
});
test("pow_([0], [-1])", async () => {
    await f("pow_", [[0],[-1]], [["+Inf"]]);
});
test("pow_([-2], [3])", async () => {
    await f("pow_", [[-2],[3]], [[-8]]);
});
test("pow_([-2], [0])", async () => {
    await f("pow_", [[-2],[0]], [[1]]);
});
test("pow_([-2], [0.5])", async () => {
    await f("pow_", [[-2],[0.5]], [["NaN"]]);
});
test("pow_([2], [0])", async () => {
    await f("pow_", [[2],[0]], [[1]]);
});
test("rad2deg([-2])", async () => {
    await f("rad2deg", [[-2]], [[-114.59156036376953]]);
});
test("rad2deg([-2]) gradient", async () => {
    await b("rad2deg", [[-2]], [[57.295780181884766]], false);
});
test("rad2deg([-1])", async () => {
    await f("rad2deg", [[-1]], [[-57.295780181884766]]);
});
test("rad2deg([-1]) gradient", async () => {
    await b("rad2deg", [[-1]], [[57.295780181884766]], false);
});
test("rad2deg([-0.5])", async () => {
    await f("rad2deg", [[-0.5]], [[-28.647890090942383]]);
});
test("rad2deg([-0.5]) gradient", async () => {
    await b("rad2deg", [[-0.5]], [[57.295780181884766]], false);
});
test("rad2deg([0])", async () => {
    await f("rad2deg", [[0]], [[0]]);
});
test("rad2deg([0]) gradient", async () => {
    await b("rad2deg", [[0]], [[57.295780181884766]], false);
});
test("rad2deg([0.5])", async () => {
    await f("rad2deg", [[0.5]], [[28.647890090942383]]);
});
test("rad2deg([0.5]) gradient", async () => {
    await b("rad2deg", [[0.5]], [[57.295780181884766]], false);
});
test("rad2deg([1])", async () => {
    await f("rad2deg", [[1]], [[57.295780181884766]]);
});
test("rad2deg([1]) gradient", async () => {
    await b("rad2deg", [[1]], [[57.295780181884766]], false);
});
test("rad2deg([2])", async () => {
    await f("rad2deg", [[2]], [[114.59156036376953]]);
});
test("rad2deg([2]) gradient", async () => {
    await b("rad2deg", [[2]], [[57.295780181884766]], false);
});
test("rad2deg_([-2])", async () => {
    await f("rad2deg_", [[-2]], [[-114.59156036376953]]);
});
test("rad2deg_([-1])", async () => {
    await f("rad2deg_", [[-1]], [[-57.295780181884766]]);
});
test("rad2deg_([-0.5])", async () => {
    await f("rad2deg_", [[-0.5]], [[-28.647890090942383]]);
});
test("rad2deg_([0])", async () => {
    await f("rad2deg_", [[0]], [[0]]);
});
test("rad2deg_([0.5])", async () => {
    await f("rad2deg_", [[0.5]], [[28.647890090942383]]);
});
test("rad2deg_([1])", async () => {
    await f("rad2deg_", [[1]], [[57.295780181884766]]);
});
test("rad2deg_([2])", async () => {
    await f("rad2deg_", [[2]], [[114.59156036376953]]);
});
test("reciprocal([-2])", async () => {
    await f("reciprocal", [[-2]], [[-0.5]]);
});
test("reciprocal([-2]) gradient", async () => {
    await b("reciprocal", [[-2]], [[-0.25]], false);
});
test("reciprocal([-1])", async () => {
    await f("reciprocal", [[-1]], [[-1]]);
});
test("reciprocal([-1]) gradient", async () => {
    await b("reciprocal", [[-1]], [[-1]], false);
});
test("reciprocal([-0.5])", async () => {
    await f("reciprocal", [[-0.5]], [[-2]]);
});
test("reciprocal([-0.5]) gradient", async () => {
    await b("reciprocal", [[-0.5]], [[-4]], false);
});
test("reciprocal([0])", async () => {
    await f("reciprocal", [[0]], [["+Inf"]]);
});
test("reciprocal([0]) gradient", async () => {
    await b("reciprocal", [[0]], [["-Inf"]], false);
});
test("reciprocal([0.5])", async () => {
    await f("reciprocal", [[0.5]], [[2]]);
});
test("reciprocal([0.5]) gradient", async () => {
    await b("reciprocal", [[0.5]], [[-4]], false);
});
test("reciprocal([1])", async () => {
    await f("reciprocal", [[1]], [[1]]);
});
test("reciprocal([1]) gradient", async () => {
    await b("reciprocal", [[1]], [[-1]], false);
});
test("reciprocal([2])", async () => {
    await f("reciprocal", [[2]], [[0.5]]);
});
test("reciprocal([2]) gradient", async () => {
    await b("reciprocal", [[2]], [[-0.25]], false);
});
test("reciprocal_([-2])", async () => {
    await f("reciprocal_", [[-2]], [[-0.5]]);
});
test("reciprocal_([-1])", async () => {
    await f("reciprocal_", [[-1]], [[-1]]);
});
test("reciprocal_([-0.5])", async () => {
    await f("reciprocal_", [[-0.5]], [[-2]]);
});
test("reciprocal_([0])", async () => {
    await f("reciprocal_", [[0]], [["+Inf"]]);
});
test("reciprocal_([0.5])", async () => {
    await f("reciprocal_", [[0.5]], [[2]]);
});
test("reciprocal_([1])", async () => {
    await f("reciprocal_", [[1]], [[1]]);
});
test("reciprocal_([2])", async () => {
    await f("reciprocal_", [[2]], [[0.5]]);
});
test("relu([-2])", async () => {
    await f("relu", [[-2]], [[0]]);
});
test("relu([-2]) gradient", async () => {
    await b("relu", [[-2]], [[0]], false);
});
test("relu([-1])", async () => {
    await f("relu", [[-1]], [[0]]);
});
test("relu([-1]) gradient", async () => {
    await b("relu", [[-1]], [[0]], false);
});
test("relu([-0.5])", async () => {
    await f("relu", [[-0.5]], [[0]]);
});
test("relu([-0.5]) gradient", async () => {
    await b("relu", [[-0.5]], [[0]], false);
});
test("relu([0])", async () => {
    await f("relu", [[0]], [[0]]);
});
test("relu([0]) gradient", async () => {
    await b("relu", [[0]], [[0]], false);
});
test("relu([0.5])", async () => {
    await f("relu", [[0.5]], [[0.5]]);
});
test("relu([0.5]) gradient", async () => {
    await b("relu", [[0.5]], [[1]], false);
});
test("relu([1])", async () => {
    await f("relu", [[1]], [[1]]);
});
test("relu([1]) gradient", async () => {
    await b("relu", [[1]], [[1]], false);
});
test("relu([2])", async () => {
    await f("relu", [[2]], [[2]]);
});
test("relu([2]) gradient", async () => {
    await b("relu", [[2]], [[1]], false);
});
test("relu_([-2])", async () => {
    await f("relu_", [[-2]], [[0]]);
});
test("relu_([-1])", async () => {
    await f("relu_", [[-1]], [[0]]);
});
test("relu_([-0.5])", async () => {
    await f("relu_", [[-0.5]], [[0]]);
});
test("relu_([0])", async () => {
    await f("relu_", [[0]], [[0]]);
});
test("relu_([0.5])", async () => {
    await f("relu_", [[0.5]], [[0.5]]);
});
test("relu_([1])", async () => {
    await f("relu_", [[1]], [[1]]);
});
test("relu_([2])", async () => {
    await f("relu_", [[2]], [[2]]);
});
test("round([-2])", async () => {
    await f("round", [[-2]], [[-2]]);
});
test("round([-2]) gradient", async () => {
    await b("round", [[-2]], [[0]], false);
});
test("round([-1])", async () => {
    await f("round", [[-1]], [[-1]]);
});
test("round([-1]) gradient", async () => {
    await b("round", [[-1]], [[0]], false);
});
test("round([-0.5])", async () => {
    await f("round", [[-0.5]], [[0]]);
});
test("round([-0.5]) gradient", async () => {
    await b("round", [[-0.5]], [[0]], false);
});
test("round([0])", async () => {
    await f("round", [[0]], [[0]]);
});
test("round([0]) gradient", async () => {
    await b("round", [[0]], [[0]], false);
});
test("round([0.5])", async () => {
    await f("round", [[0.5]], [[0]]);
});
test("round([0.5]) gradient", async () => {
    await b("round", [[0.5]], [[0]], false);
});
test("round([1])", async () => {
    await f("round", [[1]], [[1]]);
});
test("round([1]) gradient", async () => {
    await b("round", [[1]], [[0]], false);
});
test("round([2])", async () => {
    await f("round", [[2]], [[2]]);
});
test("round([2]) gradient", async () => {
    await b("round", [[2]], [[0]], false);
});
test("round_([-2])", async () => {
    await f("round_", [[-2]], [[-2]]);
});
test("round_([-1])", async () => {
    await f("round_", [[-1]], [[-1]]);
});
test("round_([-0.5])", async () => {
    await f("round_", [[-0.5]], [[0]]);
});
test("round_([0])", async () => {
    await f("round_", [[0]], [[0]]);
});
test("round_([0.5])", async () => {
    await f("round_", [[0.5]], [[0]]);
});
test("round_([1])", async () => {
    await f("round_", [[1]], [[1]]);
});
test("round_([2])", async () => {
    await f("round_", [[2]], [[2]]);
});
test("rsqrt([-2])", async () => {
    await f("rsqrt", [[-2]], [["NaN"]]);
});
test("rsqrt([-2]) gradient", async () => {
    await b("rsqrt", [[-2]], [["NaN"]], false);
});
test("rsqrt([-1])", async () => {
    await f("rsqrt", [[-1]], [["NaN"]]);
});
test("rsqrt([-1]) gradient", async () => {
    await b("rsqrt", [[-1]], [["NaN"]], false);
});
test("rsqrt([-0.5])", async () => {
    await f("rsqrt", [[-0.5]], [["NaN"]]);
});
test("rsqrt([-0.5]) gradient", async () => {
    await b("rsqrt", [[-0.5]], [["NaN"]], false);
});
test("rsqrt([0])", async () => {
    await f("rsqrt", [[0]], [["+Inf"]]);
});
test("rsqrt([0]) gradient", async () => {
    await b("rsqrt", [[0]], [["-Inf"]], false);
});
test("rsqrt([0.5])", async () => {
    await f("rsqrt", [[0.5]], [[1.4142135381698608]]);
});
test("rsqrt([0.5]) gradient", async () => {
    await b("rsqrt", [[0.5]], [[-1.4142134189605713]], false);
});
test("rsqrt([1])", async () => {
    await f("rsqrt", [[1]], [[1]]);
});
test("rsqrt([1]) gradient", async () => {
    await b("rsqrt", [[1]], [[-0.5]], false);
});
test("rsqrt([2])", async () => {
    await f("rsqrt", [[2]], [[0.7071067690849304]]);
});
test("rsqrt([2]) gradient", async () => {
    await b("rsqrt", [[2]], [[-0.1767766773700714]], false);
});
test("rsqrt_([-2])", async () => {
    await f("rsqrt_", [[-2]], [["NaN"]]);
});
test("rsqrt_([-1])", async () => {
    await f("rsqrt_", [[-1]], [["NaN"]]);
});
test("rsqrt_([-0.5])", async () => {
    await f("rsqrt_", [[-0.5]], [["NaN"]]);
});
test("rsqrt_([0])", async () => {
    await f("rsqrt_", [[0]], [["+Inf"]]);
});
test("rsqrt_([0.5])", async () => {
    await f("rsqrt_", [[0.5]], [[1.4142135381698608]]);
});
test("rsqrt_([1])", async () => {
    await f("rsqrt_", [[1]], [[1]]);
});
test("rsqrt_([2])", async () => {
    await f("rsqrt_", [[2]], [[0.7071067690849304]]);
});
test("sigmoid([-2])", async () => {
    await f("sigmoid", [[-2]], [[0.11920291930437088]]);
});
test("sigmoid([-2]) gradient", async () => {
    await b("sigmoid", [[-2]], [[0.10499358177185059]], false);
});
test("sigmoid([-1])", async () => {
    await f("sigmoid", [[-1]], [[0.2689414322376251]]);
});
test("sigmoid([-1]) gradient", async () => {
    await b("sigmoid", [[-1]], [[0.1966119408607483]], false);
});
test("sigmoid([-0.5])", async () => {
    await f("sigmoid", [[-0.5]], [[0.3775406777858734]]);
});
test("sigmoid([-0.5]) gradient", async () => {
    await b("sigmoid", [[-0.5]], [[0.23500370979309082]], false);
});
test("sigmoid([0])", async () => {
    await f("sigmoid", [[0]], [[0.5]]);
});
test("sigmoid([0]) gradient", async () => {
    await b("sigmoid", [[0]], [[0.25]], false);
});
test("sigmoid([0.5])", async () => {
    await f("sigmoid", [[0.5]], [[0.622459352016449]]);
});
test("sigmoid([0.5]) gradient", async () => {
    await b("sigmoid", [[0.5]], [[0.23500370979309082]], false);
});
test("sigmoid([1])", async () => {
    await f("sigmoid", [[1]], [[0.7310585975646973]]);
});
test("sigmoid([1]) gradient", async () => {
    await b("sigmoid", [[1]], [[0.1966119259595871]], false);
});
test("sigmoid([2])", async () => {
    await f("sigmoid", [[2]], [[0.8807970285415649]]);
});
test("sigmoid([2]) gradient", async () => {
    await b("sigmoid", [[2]], [[0.10499362647533417]], false);
});
test("sigmoid_([-2])", async () => {
    await f("sigmoid_", [[-2]], [[0.11920291930437088]]);
});
test("sigmoid_([-1])", async () => {
    await f("sigmoid_", [[-1]], [[0.2689414322376251]]);
});
test("sigmoid_([-0.5])", async () => {
    await f("sigmoid_", [[-0.5]], [[0.3775406777858734]]);
});
test("sigmoid_([0])", async () => {
    await f("sigmoid_", [[0]], [[0.5]]);
});
test("sigmoid_([0.5])", async () => {
    await f("sigmoid_", [[0.5]], [[0.622459352016449]]);
});
test("sigmoid_([1])", async () => {
    await f("sigmoid_", [[1]], [[0.7310585975646973]]);
});
test("sigmoid_([2])", async () => {
    await f("sigmoid_", [[2]], [[0.8807970285415649]]);
});
test("sign([-2])", async () => {
    await f("sign", [[-2]], [[-1]]);
});
test("sign([-2]) gradient", async () => {
    await b("sign", [[-2]], [[0]], false);
});
test("sign([-1])", async () => {
    await f("sign", [[-1]], [[-1]]);
});
test("sign([-1]) gradient", async () => {
    await b("sign", [[-1]], [[0]], false);
});
test("sign([-0.5])", async () => {
    await f("sign", [[-0.5]], [[-1]]);
});
test("sign([-0.5]) gradient", async () => {
    await b("sign", [[-0.5]], [[0]], false);
});
test("sign([0])", async () => {
    await f("sign", [[0]], [[0]]);
});
test("sign([0]) gradient", async () => {
    await b("sign", [[0]], [[0]], false);
});
test("sign([0.5])", async () => {
    await f("sign", [[0.5]], [[1]]);
});
test("sign([0.5]) gradient", async () => {
    await b("sign", [[0.5]], [[0]], false);
});
test("sign([1])", async () => {
    await f("sign", [[1]], [[1]]);
});
test("sign([1]) gradient", async () => {
    await b("sign", [[1]], [[0]], false);
});
test("sign([2])", async () => {
    await f("sign", [[2]], [[1]]);
});
test("sign([2]) gradient", async () => {
    await b("sign", [[2]], [[0]], false);
});
test("sign_([-2])", async () => {
    await f("sign_", [[-2]], [[-1]]);
});
test("sign_([-1])", async () => {
    await f("sign_", [[-1]], [[-1]]);
});
test("sign_([-0.5])", async () => {
    await f("sign_", [[-0.5]], [[-1]]);
});
test("sign_([0])", async () => {
    await f("sign_", [[0]], [[0]]);
});
test("sign_([0.5])", async () => {
    await f("sign_", [[0.5]], [[1]]);
});
test("sign_([1])", async () => {
    await f("sign_", [[1]], [[1]]);
});
test("sign_([2])", async () => {
    await f("sign_", [[2]], [[1]]);
});
test("silu([-2])", async () => {
    await f("silu", [[-2]], [[-0.23840583860874176]]);
});
test("silu([-2]) gradient", async () => {
    await b("silu", [[-2]], [[-0.09078425168991089]], false);
});
test("silu([-1])", async () => {
    await f("silu", [[-1]], [[-0.2689414322376251]]);
});
test("silu([-1]) gradient", async () => {
    await b("silu", [[-1]], [[0.07232948392629623]], false);
});
test("silu([-0.5])", async () => {
    await f("silu", [[-0.5]], [[-0.1887703388929367]]);
});
test("silu([-0.5]) gradient", async () => {
    await b("silu", [[-0.5]], [[0.260038822889328]], false);
});
test("silu([0])", async () => {
    await f("silu", [[0]], [[0]]);
});
test("silu([0]) gradient", async () => {
    await b("silu", [[0]], [[0.5]], false);
});
test("silu([0.5])", async () => {
    await f("silu", [[0.5]], [[0.3112296760082245]]);
});
test("silu([0.5]) gradient", async () => {
    await b("silu", [[0.5]], [[0.7399612069129944]], false);
});
test("silu([1])", async () => {
    await f("silu", [[1]], [[0.7310585975646973]]);
});
test("silu([1]) gradient", async () => {
    await b("silu", [[1]], [[0.9276705384254456]], false);
});
test("silu([2])", async () => {
    await f("silu", [[2]], [[1.7615940570831299]]);
});
test("silu([2]) gradient", async () => {
    await b("silu", [[2]], [[1.0907843112945557]], false);
});
test("silu_([-2])", async () => {
    await f("silu_", [[-2]], [[-0.23840583860874176]]);
});
test("silu_([-1])", async () => {
    await f("silu_", [[-1]], [[-0.2689414322376251]]);
});
test("silu_([-0.5])", async () => {
    await f("silu_", [[-0.5]], [[-0.1887703388929367]]);
});
test("silu_([0])", async () => {
    await f("silu_", [[0]], [[0]]);
});
test("silu_([0.5])", async () => {
    await f("silu_", [[0.5]], [[0.3112296760082245]]);
});
test("silu_([1])", async () => {
    await f("silu_", [[1]], [[0.7310585975646973]]);
});
test("silu_([2])", async () => {
    await f("silu_", [[2]], [[1.7615940570831299]]);
});
test("sin([-2])", async () => {
    await f("sin", [[-2]], [[-0.9092974066734314]]);
});
test("sin([-2]) gradient", async () => {
    await b("sin", [[-2]], [[-0.416146844625473]], false);
});
test("sin([-1])", async () => {
    await f("sin", [[-1]], [[-0.8414709568023682]]);
});
test("sin([-1]) gradient", async () => {
    await b("sin", [[-1]], [[0.5403023362159729]], false);
});
test("sin([-0.5])", async () => {
    await f("sin", [[-0.5]], [[-0.4794255495071411]]);
});
test("sin([-0.5]) gradient", async () => {
    await b("sin", [[-0.5]], [[0.8775825500488281]], false);
});
test("sin([0])", async () => {
    await f("sin", [[0]], [[0]]);
});
test("sin([0]) gradient", async () => {
    await b("sin", [[0]], [[1]], false);
});
test("sin([0.5])", async () => {
    await f("sin", [[0.5]], [[0.4794255495071411]]);
});
test("sin([0.5]) gradient", async () => {
    await b("sin", [[0.5]], [[0.8775825500488281]], false);
});
test("sin([1])", async () => {
    await f("sin", [[1]], [[0.8414709568023682]]);
});
test("sin([1]) gradient", async () => {
    await b("sin", [[1]], [[0.5403023362159729]], false);
});
test("sin([2])", async () => {
    await f("sin", [[2]], [[0.9092974066734314]]);
});
test("sin([2]) gradient", async () => {
    await b("sin", [[2]], [[-0.416146844625473]], false);
});
test("sin_([-2])", async () => {
    await f("sin_", [[-2]], [[-0.9092974066734314]]);
});
test("sin_([-1])", async () => {
    await f("sin_", [[-1]], [[-0.8414709568023682]]);
});
test("sin_([-0.5])", async () => {
    await f("sin_", [[-0.5]], [[-0.4794255495071411]]);
});
test("sin_([0])", async () => {
    await f("sin_", [[0]], [[0]]);
});
test("sin_([0.5])", async () => {
    await f("sin_", [[0.5]], [[0.4794255495071411]]);
});
test("sin_([1])", async () => {
    await f("sin_", [[1]], [[0.8414709568023682]]);
});
test("sin_([2])", async () => {
    await f("sin_", [[2]], [[0.9092974066734314]]);
});
test("sinc([-2])", async () => {
    await f("sinc", [[-2]], [[2.7827534054836178e-8]]);
});
test("sinc([-2]) gradient", async () => {
    await b("sinc", [[-2]], [[-0.5]], false);
});
test("sinc([-1])", async () => {
    await f("sinc", [[-1]], [[-2.7827534054836178e-8]]);
});
test("sinc([-1]) gradient", async () => {
    await b("sinc", [[-1]], [[1]], false);
});
test("sinc([-0.5])", async () => {
    await f("sinc", [[-0.5]], [[0.6366197466850281]]);
});
test("sinc([-0.5]) gradient", async () => {
    await b("sinc", [[-0.5]], [[1.2732396125793457]], false);
});
test("sinc([0])", async () => {
    await f("sinc", [[0]], [[1]]);
});
test("sinc([0]) gradient", async () => {
    await b("sinc", [[0]], [[0]], false);
});
test("sinc([0.5])", async () => {
    await f("sinc", [[0.5]], [[0.6366197466850281]]);
});
test("sinc([0.5]) gradient", async () => {
    await b("sinc", [[0.5]], [[-1.2732396125793457]], false);
});
test("sinc([1])", async () => {
    await f("sinc", [[1]], [[-2.7827534054836178e-8]]);
});
test("sinc([1]) gradient", async () => {
    await b("sinc", [[1]], [[-1]], false);
});
test("sinc([2])", async () => {
    await f("sinc", [[2]], [[2.7827534054836178e-8]]);
});
test("sinc([2]) gradient", async () => {
    await b("sinc", [[2]], [[0.5]], false);
});
test("sinc_([-2])", async () => {
    await f("sinc_", [[-2]], [[2.7827534054836178e-8]]);
});
test("sinc_([-1])", async () => {
    await f("sinc_", [[-1]], [[-2.7827534054836178e-8]]);
});
test("sinc_([-0.5])", async () => {
    await f("sinc_", [[-0.5]], [[0.6366197466850281]]);
});
test("sinc_([0])", async () => {
    await f("sinc_", [[0]], [[1]]);
});
test("sinc_([0.5])", async () => {
    await f("sinc_", [[0.5]], [[0.6366197466850281]]);
});
test("sinc_([1])", async () => {
    await f("sinc_", [[1]], [[-2.7827534054836178e-8]]);
});
test("sinc_([2])", async () => {
    await f("sinc_", [[2]], [[2.7827534054836178e-8]]);
});
test("sinh([-2])", async () => {
    await f("sinh", [[-2]], [[-3.6268603801727295]]);
});
test("sinh([-2]) gradient", async () => {
    await b("sinh", [[-2]], [[3.762195587158203]], false);
});
test("sinh([-1])", async () => {
    await f("sinh", [[-1]], [[-1.175201177597046]]);
});
test("sinh([-1]) gradient", async () => {
    await b("sinh", [[-1]], [[1.5430806875228882]], false);
});
test("sinh([-0.5])", async () => {
    await f("sinh", [[-0.5]], [[-0.5210952758789062]]);
});
test("sinh([-0.5]) gradient", async () => {
    await b("sinh", [[-0.5]], [[1.1276259422302246]], false);
});
test("sinh([0])", async () => {
    await f("sinh", [[0]], [[0]]);
});
test("sinh([0]) gradient", async () => {
    await b("sinh", [[0]], [[1]], false);
});
test("sinh([0.5])", async () => {
    await f("sinh", [[0.5]], [[0.5210952758789062]]);
});
test("sinh([0.5]) gradient", async () => {
    await b("sinh", [[0.5]], [[1.1276259422302246]], false);
});
test("sinh([1])", async () => {
    await f("sinh", [[1]], [[1.175201177597046]]);
});
test("sinh([1]) gradient", async () => {
    await b("sinh", [[1]], [[1.5430806875228882]], false);
});
test("sinh([2])", async () => {
    await f("sinh", [[2]], [[3.6268603801727295]]);
});
test("sinh([2]) gradient", async () => {
    await b("sinh", [[2]], [[3.762195587158203]], false);
});
test("sinh_([-2])", async () => {
    await f("sinh_", [[-2]], [[-3.6268603801727295]]);
});
test("sinh_([-1])", async () => {
    await f("sinh_", [[-1]], [[-1.175201177597046]]);
});
test("sinh_([-0.5])", async () => {
    await f("sinh_", [[-0.5]], [[-0.5210952758789062]]);
});
test("sinh_([0])", async () => {
    await f("sinh_", [[0]], [[0]]);
});
test("sinh_([0.5])", async () => {
    await f("sinh_", [[0.5]], [[0.5210952758789062]]);
});
test("sinh_([1])", async () => {
    await f("sinh_", [[1]], [[1.175201177597046]]);
});
test("sinh_([2])", async () => {
    await f("sinh_", [[2]], [[3.6268603801727295]]);
});
test("sqrt([-2])", async () => {
    await f("sqrt", [[-2]], [["NaN"]]);
});
test("sqrt([-2]) gradient", async () => {
    await b("sqrt", [[-2]], [["NaN"]], false);
});
test("sqrt([-1])", async () => {
    await f("sqrt", [[-1]], [["NaN"]]);
});
test("sqrt([-1]) gradient", async () => {
    await b("sqrt", [[-1]], [["NaN"]], false);
});
test("sqrt([-0.5])", async () => {
    await f("sqrt", [[-0.5]], [["NaN"]]);
});
test("sqrt([-0.5]) gradient", async () => {
    await b("sqrt", [[-0.5]], [["NaN"]], false);
});
test("sqrt([0])", async () => {
    await f("sqrt", [[0]], [[0]]);
});
test("sqrt([0]) gradient", async () => {
    await b("sqrt", [[0]], [["+Inf"]], false);
});
test("sqrt([0.5])", async () => {
    await f("sqrt", [[0.5]], [[0.7071067690849304]]);
});
test("sqrt([0.5]) gradient", async () => {
    await b("sqrt", [[0.5]], [[0.7071067690849304]], false);
});
test("sqrt([1])", async () => {
    await f("sqrt", [[1]], [[1]]);
});
test("sqrt([1]) gradient", async () => {
    await b("sqrt", [[1]], [[0.5]], false);
});
test("sqrt([2])", async () => {
    await f("sqrt", [[2]], [[1.4142135381698608]]);
});
test("sqrt([2]) gradient", async () => {
    await b("sqrt", [[2]], [[0.3535533845424652]], false);
});
test("sqrt_([-2])", async () => {
    await f("sqrt_", [[-2]], [["NaN"]]);
});
test("sqrt_([-1])", async () => {
    await f("sqrt_", [[-1]], [["NaN"]]);
});
test("sqrt_([-0.5])", async () => {
    await f("sqrt_", [[-0.5]], [["NaN"]]);
});
test("sqrt_([0])", async () => {
    await f("sqrt_", [[0]], [[0]]);
});
test("sqrt_([0.5])", async () => {
    await f("sqrt_", [[0.5]], [[0.7071067690849304]]);
});
test("sqrt_([1])", async () => {
    await f("sqrt_", [[1]], [[1]]);
});
test("sqrt_([2])", async () => {
    await f("sqrt_", [[2]], [[1.4142135381698608]]);
});
test("square([-2])", async () => {
    await f("square", [[-2]], [[4]]);
});
test("square([-2]) gradient", async () => {
    await b("square", [[-2]], [[-4]], false);
});
test("square([-1])", async () => {
    await f("square", [[-1]], [[1]]);
});
test("square([-1]) gradient", async () => {
    await b("square", [[-1]], [[-2]], false);
});
test("square([-0.5])", async () => {
    await f("square", [[-0.5]], [[0.25]]);
});
test("square([-0.5]) gradient", async () => {
    await b("square", [[-0.5]], [[-1]], false);
});
test("square([0])", async () => {
    await f("square", [[0]], [[0]]);
});
test("square([0]) gradient", async () => {
    await b("square", [[0]], [[0]], false);
});
test("square([0.5])", async () => {
    await f("square", [[0.5]], [[0.25]]);
});
test("square([0.5]) gradient", async () => {
    await b("square", [[0.5]], [[1]], false);
});
test("square([1])", async () => {
    await f("square", [[1]], [[1]]);
});
test("square([1]) gradient", async () => {
    await b("square", [[1]], [[2]], false);
});
test("square([2])", async () => {
    await f("square", [[2]], [[4]]);
});
test("square([2]) gradient", async () => {
    await b("square", [[2]], [[4]], false);
});
test("square_([-2])", async () => {
    await f("square_", [[-2]], [[4]]);
});
test("square_([-1])", async () => {
    await f("square_", [[-1]], [[1]]);
});
test("square_([-0.5])", async () => {
    await f("square_", [[-0.5]], [[0.25]]);
});
test("square_([0])", async () => {
    await f("square_", [[0]], [[0]]);
});
test("square_([0.5])", async () => {
    await f("square_", [[0.5]], [[0.25]]);
});
test("square_([1])", async () => {
    await f("square_", [[1]], [[1]]);
});
test("square_([2])", async () => {
    await f("square_", [[2]], [[4]]);
});
test("sub([-0.5], -0.5)", async () => {
    await f("sub", [[-0.5],-0.5], [[0]]);
});
test("sub([-0.5], -0.5) gradient", async () => {
    await b("sub", [[-0.5],-0.5], [[1],0], false);
});
test("sub([-0.5], [0])", async () => {
    await f("sub", [[-0.5],[0]], [[-0.5]]);
});
test("sub([-0.5], [0]) gradient", async () => {
    await b("sub", [[-0.5],[0]], [[1],[-1]], false);
});
test("sub([-0.5], [0.30000001192092896])", async () => {
    await f("sub", [[-0.5],[0.30000001192092896]], [[-0.800000011920929]]);
});
test("sub([-0.5], [0.30000001192092896]) gradient", async () => {
    await b("sub", [[-0.5],[0.30000001192092896]], [[1],[-1]], false);
});
test("sub([0], [-0.5])", async () => {
    await f("sub", [[0],[-0.5]], [[0.5]]);
});
test("sub([0], [-0.5]) gradient", async () => {
    await b("sub", [[0],[-0.5]], [[1],[-1]], false);
});
test("sub([0], [0])", async () => {
    await f("sub", [[0],[0]], [[0]]);
});
test("sub([0], [0]) gradient", async () => {
    await b("sub", [[0],[0]], [[1],[-1]], false);
});
test("sub([0], [0.30000001192092896])", async () => {
    await f("sub", [[0],[0.30000001192092896]], [[-0.30000001192092896]]);
});
test("sub([0], [0.30000001192092896]) gradient", async () => {
    await b("sub", [[0],[0.30000001192092896]], [[1],[-1]], false);
});
test("sub([0.30000001192092896], [-0.5])", async () => {
    await f("sub", [[0.30000001192092896],[-0.5]], [[0.800000011920929]]);
});
test("sub([0.30000001192092896], [-0.5]) gradient", async () => {
    await b("sub", [[0.30000001192092896],[-0.5]], [[1],[-1]], false);
});
test("sub([0.30000001192092896], [0])", async () => {
    await f("sub", [[0.30000001192092896],[0]], [[0.30000001192092896]]);
});
test("sub([0.30000001192092896], [0]) gradient", async () => {
    await b("sub", [[0.30000001192092896],[0]], [[1],[-1]], false);
});
test("sub([0.30000001192092896], [0.30000001192092896])", async () => {
    await f("sub", [[0.30000001192092896],[0.30000001192092896]], [[0]]);
});
test("sub([0.30000001192092896], [0.30000001192092896]) gradient", async () => {
    await b("sub", [[0.30000001192092896],[0.30000001192092896]], [[1],[-1]], false);
});
test("sub([1], [3])", async () => {
    await f("sub", [[1],[3]], [[-2]]);
});
test("sub([1], [3]) gradient", async () => {
    await b("sub", [[1],[3]], [[1],[-1]], false);
});
test("sub([1], 3)", async () => {
    await f("sub", [[1],3], [[-2]]);
});
test("sub([1], 3) gradient", async () => {
    await b("sub", [[1],3], [[1],0], false);
});
test("sub([1], [3], 0)", async () => {
    await f("sub", [[1],[3],0], [[1]]);
});
test("sub([1], [3], 0) gradient", async () => {
    await b("sub", [[1],[3],0], [[1],[0]], false);
});
test("sub([1], 3, 0)", async () => {
    await f("sub", [[1],3,0], [[1]]);
});
test("sub([1], 3, 0) gradient", async () => {
    await b("sub", [[1],3,0], [[1],0], false);
});
test("sub([1], [3], 2)", async () => {
    await f("sub", [[1],[3],2], [[-5]]);
});
test("sub([1], [3], 2) gradient", async () => {
    await b("sub", [[1],[3],2], [[1],[-2]], false);
});
test("sub([1], 3, 2)", async () => {
    await f("sub", [[1],3,2], [[-5]]);
});
test("sub([1], 3, 2) gradient", async () => {
    await b("sub", [[1],3,2], [[1],0], false);
});
test("sub([1], [3], -3)", async () => {
    await f("sub", [[1],[3],-3], [[10]]);
});
test("sub([1], [3], -3) gradient", async () => {
    await b("sub", [[1],[3],-3], [[1],[3]], false);
});
test("sub([1], 3, -3)", async () => {
    await f("sub", [[1],3,-3], [[10]]);
});
test("sub([1], 3, -3) gradient", async () => {
    await b("sub", [[1],3,-3], [[1],0], false);
});
test("sub_([-0.5], [-0.5])", async () => {
    await f("sub_", [[-0.5],[-0.5]], [[0]]);
});
test("sub_([-0.5], [0])", async () => {
    await f("sub_", [[-0.5],[0]], [[-0.5]]);
});
test("sub_([-0.5], [0.30000001192092896])", async () => {
    await f("sub_", [[-0.5],[0.30000001192092896]], [[-0.800000011920929]]);
});
test("sub_([0], [-0.5])", async () => {
    await f("sub_", [[0],[-0.5]], [[0.5]]);
});
test("sub_([0], [0])", async () => {
    await f("sub_", [[0],[0]], [[0]]);
});
test("sub_([0], [0.30000001192092896])", async () => {
    await f("sub_", [[0],[0.30000001192092896]], [[-0.30000001192092896]]);
});
test("sub_([0.30000001192092896], [-0.5])", async () => {
    await f("sub_", [[0.30000001192092896],[-0.5]], [[0.800000011920929]]);
});
test("sub_([0.30000001192092896], [0])", async () => {
    await f("sub_", [[0.30000001192092896],[0]], [[0.30000001192092896]]);
});
test("sub_([0.30000001192092896], [0.30000001192092896])", async () => {
    await f("sub_", [[0.30000001192092896],[0.30000001192092896]], [[0]]);
});
test("sub_([1], [3])", async () => {
    await f("sub_", [[1],[3]], [[-2]]);
});
test("sub_([1], 3)", async () => {
    await f("sub_", [[1],3], [[-2]]);
});
test("sub_([1], [3], 0)", async () => {
    await f("sub_", [[1],[3],0], [[1]]);
});
test("sub_([1], 3, 0)", async () => {
    await f("sub_", [[1],3,0], [[1]]);
});
test("sub_([1], [3], 2)", async () => {
    await f("sub_", [[1],[3],2], [[-5]]);
});
test("sub_([1], 3, 2)", async () => {
    await f("sub_", [[1],3,2], [[-5]]);
});
test("sub_([1], [3], -3)", async () => {
    await f("sub_", [[1],[3],-3], [[10]]);
});
test("sub_([1], 3, -3)", async () => {
    await f("sub_", [[1],3,-3], [[10]]);
});
test("tan([-2])", async () => {
    await f("tan", [[-2]], [[2.185039758682251]]);
});
test("tan([-2]) gradient", async () => {
    await b("tan", [[-2]], [[5.7743988037109375]], false);
});
test("tan([-1])", async () => {
    await f("tan", [[-1]], [[-1.5574077367782593]]);
});
test("tan([-1]) gradient", async () => {
    await b("tan", [[-1]], [[3.425518751144409]], false);
});
test("tan([-0.5])", async () => {
    await f("tan", [[-0.5]], [[-0.5463024973869324]]);
});
test("tan([-0.5]) gradient", async () => {
    await b("tan", [[-0.5]], [[1.2984464168548584]], false);
});
test("tan([0])", async () => {
    await f("tan", [[0]], [[0]]);
});
test("tan([0]) gradient", async () => {
    await b("tan", [[0]], [[1]], false);
});
test("tan([0.5])", async () => {
    await f("tan", [[0.5]], [[0.5463024973869324]]);
});
test("tan([0.5]) gradient", async () => {
    await b("tan", [[0.5]], [[1.2984464168548584]], false);
});
test("tan([1])", async () => {
    await f("tan", [[1]], [[1.5574077367782593]]);
});
test("tan([1]) gradient", async () => {
    await b("tan", [[1]], [[3.425518751144409]], false);
});
test("tan([2])", async () => {
    await f("tan", [[2]], [[-2.185039758682251]]);
});
test("tan([2]) gradient", async () => {
    await b("tan", [[2]], [[5.7743988037109375]], false);
});
test("tan_([-2])", async () => {
    await f("tan_", [[-2]], [[2.185039758682251]]);
});
test("tan_([-1])", async () => {
    await f("tan_", [[-1]], [[-1.5574077367782593]]);
});
test("tan_([-0.5])", async () => {
    await f("tan_", [[-0.5]], [[-0.5463024973869324]]);
});
test("tan_([0])", async () => {
    await f("tan_", [[0]], [[0]]);
});
test("tan_([0.5])", async () => {
    await f("tan_", [[0.5]], [[0.5463024973869324]]);
});
test("tan_([1])", async () => {
    await f("tan_", [[1]], [[1.5574077367782593]]);
});
test("tan_([2])", async () => {
    await f("tan_", [[2]], [[-2.185039758682251]]);
});
test("tanh([-2])", async () => {
    await f("tanh", [[-2]], [[-0.9640275835990906]]);
});
test("tanh([-2]) gradient", async () => {
    await b("tanh", [[-2]], [[0.07065081596374512]], false);
});
test("tanh([-1])", async () => {
    await f("tanh", [[-1]], [[-0.7615941762924194]]);
});
test("tanh([-1]) gradient", async () => {
    await b("tanh", [[-1]], [[0.41997429728507996]], false);
});
test("tanh([-0.5])", async () => {
    await f("tanh", [[-0.5]], [[-0.46211716532707214]]);
});
test("tanh([-0.5]) gradient", async () => {
    await b("tanh", [[-0.5]], [[0.7864477038383484]], false);
});
test("tanh([0])", async () => {
    await f("tanh", [[0]], [[0]]);
});
test("tanh([0]) gradient", async () => {
    await b("tanh", [[0]], [[1]], false);
});
test("tanh([0.5])", async () => {
    await f("tanh", [[0.5]], [[0.46211716532707214]]);
});
test("tanh([0.5]) gradient", async () => {
    await b("tanh", [[0.5]], [[0.7864477038383484]], false);
});
test("tanh([1])", async () => {
    await f("tanh", [[1]], [[0.7615941762924194]]);
});
test("tanh([1]) gradient", async () => {
    await b("tanh", [[1]], [[0.41997429728507996]], false);
});
test("tanh([2])", async () => {
    await f("tanh", [[2]], [[0.9640275835990906]]);
});
test("tanh([2]) gradient", async () => {
    await b("tanh", [[2]], [[0.07065081596374512]], false);
});
test("tanh_([-2])", async () => {
    await f("tanh_", [[-2]], [[-0.9640275835990906]]);
});
test("tanh_([-1])", async () => {
    await f("tanh_", [[-1]], [[-0.7615941762924194]]);
});
test("tanh_([-0.5])", async () => {
    await f("tanh_", [[-0.5]], [[-0.46211716532707214]]);
});
test("tanh_([0])", async () => {
    await f("tanh_", [[0]], [[0]]);
});
test("tanh_([0.5])", async () => {
    await f("tanh_", [[0.5]], [[0.46211716532707214]]);
});
test("tanh_([1])", async () => {
    await f("tanh_", [[1]], [[0.7615941762924194]]);
});
test("tanh_([2])", async () => {
    await f("tanh_", [[2]], [[0.9640275835990906]]);
});
test("trunc([-2])", async () => {
    await f("trunc", [[-2]], [[-2]]);
});
test("trunc([-2]) gradient", async () => {
    await b("trunc", [[-2]], [[0]], false);
});
test("trunc([-1])", async () => {
    await f("trunc", [[-1]], [[-1]]);
});
test("trunc([-1]) gradient", async () => {
    await b("trunc", [[-1]], [[0]], false);
});
test("trunc([-0.5])", async () => {
    await f("trunc", [[-0.5]], [[0]]);
});
test("trunc([-0.5]) gradient", async () => {
    await b("trunc", [[-0.5]], [[0]], false);
});
test("trunc([0])", async () => {
    await f("trunc", [[0]], [[0]]);
});
test("trunc([0]) gradient", async () => {
    await b("trunc", [[0]], [[0]], false);
});
test("trunc([0.5])", async () => {
    await f("trunc", [[0.5]], [[0]]);
});
test("trunc([0.5]) gradient", async () => {
    await b("trunc", [[0.5]], [[0]], false);
});
test("trunc([1])", async () => {
    await f("trunc", [[1]], [[1]]);
});
test("trunc([1]) gradient", async () => {
    await b("trunc", [[1]], [[0]], false);
});
test("trunc([2])", async () => {
    await f("trunc", [[2]], [[2]]);
});
test("trunc([2]) gradient", async () => {
    await b("trunc", [[2]], [[0]], false);
});
test("trunc_([-2])", async () => {
    await f("trunc_", [[-2]], [[-2]]);
});
test("trunc_([-1])", async () => {
    await f("trunc_", [[-1]], [[-1]]);
});
test("trunc_([-0.5])", async () => {
    await f("trunc_", [[-0.5]], [[0]]);
});
test("trunc_([0])", async () => {
    await f("trunc_", [[0]], [[0]]);
});
test("trunc_([0.5])", async () => {
    await f("trunc_", [[0.5]], [[0]]);
});
test("trunc_([1])", async () => {
    await f("trunc_", [[1]], [[1]]);
});
test("trunc_([2])", async () => {
    await f("trunc_", [[2]], [[2]]);
});
test("xlogy([-0.5], -0.5)", async () => {
    await f("xlogy", [[-0.5],-0.5], [["NaN"]]);
});
test("xlogy([-0.5], -0.5) gradient", async () => {
    await b("xlogy", [[-0.5],-0.5], [["NaN"],0], false);
});
test("xlogy([-0.5], [0])", async () => {
    await f("xlogy", [[-0.5],[0]], [["+Inf"]]);
});
test("xlogy([-0.5], [0]) gradient", async () => {
    await b("xlogy", [[-0.5],[0]], [["-Inf"],["-Inf"]], false);
});
test("xlogy([-0.5], [0.30000001192092896])", async () => {
    await f("xlogy", [[-0.5],[0.30000001192092896]], [[0.6019864082336426]]);
});
test("xlogy([-0.5], [0.30000001192092896]) gradient", async () => {
    await b("xlogy", [[-0.5],[0.30000001192092896]], [[-1.2039728164672852],[-1.6666666269302368]], false);
});
test("xlogy([0], [-0.5])", async () => {
    await f("xlogy", [[0],[-0.5]], [[0]]);
});
test("xlogy([0], [-0.5]) gradient", async () => {
    await b("xlogy", [[0],[-0.5]], [[0],[0]], false);
});
test("xlogy([0], [0])", async () => {
    await f("xlogy", [[0],[0]], [[0]]);
});
test("xlogy([0], [0]) gradient", async () => {
    await b("xlogy", [[0],[0]], [[0],["NaN"]], false);
});
test("xlogy([0], [0.30000001192092896])", async () => {
    await f("xlogy", [[0],[0.30000001192092896]], [[0]]);
});
test("xlogy([0], [0.30000001192092896]) gradient", async () => {
    await b("xlogy", [[0],[0.30000001192092896]], [[-1.2039728164672852],[0]], false);
});
test("xlogy([0.30000001192092896], [-0.5])", async () => {
    await f("xlogy", [[0.30000001192092896],[-0.5]], [["NaN"]]);
});
test("xlogy([0.30000001192092896], [-0.5]) gradient", async () => {
    await b("xlogy", [[0.30000001192092896],[-0.5]], [["NaN"],[-0.6000000238418579]], false);
});
test("xlogy([0.30000001192092896], [0])", async () => {
    await f("xlogy", [[0.30000001192092896],[0]], [["-Inf"]]);
});
test("xlogy([0.30000001192092896], [0]) gradient", async () => {
    await b("xlogy", [[0.30000001192092896],[0]], [["-Inf"],["+Inf"]], false);
});
test("xlogy([0.30000001192092896], [0.30000001192092896])", async () => {
    await f("xlogy", [[0.30000001192092896],[0.30000001192092896]], [[-0.36119186878204346]]);
});
test("xlogy([0.30000001192092896], [0.30000001192092896]) gradient", async () => {
    await b("xlogy", [[0.30000001192092896],[0.30000001192092896]], [[-1.2039728164672852],[1]], false);
});
test("xlogy_([-0.5], [-0.5])", async () => {
    await f("xlogy_", [[-0.5],[-0.5]], [["NaN"]]);
});
test("xlogy_([-0.5], [0])", async () => {
    await f("xlogy_", [[-0.5],[0]], [["+Inf"]]);
});
test("xlogy_([-0.5], [0.30000001192092896])", async () => {
    await f("xlogy_", [[-0.5],[0.30000001192092896]], [[0.6019864082336426]]);
});
test("xlogy_([0], [-0.5])", async () => {
    await f("xlogy_", [[0],[-0.5]], [[0]]);
});
test("xlogy_([0], [0])", async () => {
    await f("xlogy_", [[0],[0]], [[0]]);
});
test("xlogy_([0], [0.30000001192092896])", async () => {
    await f("xlogy_", [[0],[0.30000001192092896]], [[0]]);
});
test("xlogy_([0.30000001192092896], [-0.5])", async () => {
    await f("xlogy_", [[0.30000001192092896],[-0.5]], [["NaN"]]);
});
test("xlogy_([0.30000001192092896], [0])", async () => {
    await f("xlogy_", [[0.30000001192092896],[0]], [["-Inf"]]);
});
test("xlogy_([0.30000001192092896], [0.30000001192092896])", async () => {
    await f("xlogy_", [[0.30000001192092896],[0.30000001192092896]], [[-0.36119186878204346]]);
});
test("all(-2.75, null, false)", async () => {
    await r("all", -2.75, null, false, 1);
});
test("all(-2.75, null, true)", async () => {
    await r("all", -2.75, null, true, 1);
});
test("all(-2.75, 0, false)", async () => {
    await r("all", -2.75, 0, false, 1);
});
test("all(-2.75, 0, true)", async () => {
    await r("all", -2.75, 0, true, 1);
});
test("all(-2.75, -1, false)", async () => {
    await r("all", -2.75, -1, false, 1);
});
test("all(-2.75, -1, true)", async () => {
    await r("all", -2.75, -1, true, 1);
});
test("all([-2.75,0.75,-1.25,2.25,0.25], null, false)", async () => {
    await r("all", [-2.75,0.75,-1.25,2.25,0.25], null, false, 1);
});
test("all([-2.75,0.75,-1.25,2.25,0.25], null, true)", async () => {
    await r("all", [-2.75,0.75,-1.25,2.25,0.25], null, true, [1]);
});
test("all([-2.75,0.75,-1.25,2.25,0.25], 0, false)", async () => {
    await r("all", [-2.75,0.75,-1.25,2.25,0.25], 0, false, 1);
});
test("all([-2.75,0.75,-1.25,2.25,0.25], 0, true)", async () => {
    await r("all", [-2.75,0.75,-1.25,2.25,0.25], 0, true, [1]);
});
test("all([-2.75,0.75,-1.25,2.25,0.25], -1, false)", async () => {
    await r("all", [-2.75,0.75,-1.25,2.25,0.25], -1, false, 1);
});
test("all([-2.75,0.75,-1.25,2.25,0.25], -1, true)", async () => {
    await r("all", [-2.75,0.75,-1.25,2.25,0.25], -1, true, [1]);
});
test("all([-2.75,0.75,-1.25,2.25,0.25], [0], false)", async () => {
    await r("all", [-2.75,0.75,-1.25,2.25,0.25], [0], false, 1);
});
test("all([-2.75,0.75,-1.25,2.25,0.25], [0], true)", async () => {
    await r("all", [-2.75,0.75,-1.25,2.25,0.25], [0], true, [1]);
});
test("all([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], null, false)", async () => {
    await r("all", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], null, false, 1);
});
test("all([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], null, true)", async () => {
    await r("all", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], null, true, [[1]]);
});
test("all([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], 0, false)", async () => {
    await r("all", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], 0, false, [1,1,1,1]);
});
test("all([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], 0, true)", async () => {
    await r("all", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], 0, true, [[1,1,1,1]]);
});
test("all([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], 1, false)", async () => {
    await r("all", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], 1, false, [1,1,1]);
});
test("all([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], 1, true)", async () => {
    await r("all", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], 1, true, [[1],[1],[1]]);
});
test("all([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], -1, false)", async () => {
    await r("all", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], -1, false, [1,1,1]);
});
test("all([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], -1, true)", async () => {
    await r("all", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], -1, true, [[1],[1],[1]]);
});
test("all([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [0,1], false)", async () => {
    await r("all", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [0,1], false, 1);
});
test("all([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [0,1], true)", async () => {
    await r("all", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [0,1], true, [[1]]);
});
test("all([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [1,0], false)", async () => {
    await r("all", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [1,0], false, 1);
});
test("all([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [1,0], true)", async () => {
    await r("all", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [1,0], true, [[1]]);
});
test("all([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [], false)", async () => {
    await r("all", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [], false, 1);
});
test("all([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [], true)", async () => {
    await r("all", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [], true, [[1]]);
});
test("all([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], null, false)", async () => {
    await r("all", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], null, false, 1);
});
test("all([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], null, true)", async () => {
    await r("all", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], null, true, [[[1]]]);
});
test("all([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 0, false)", async () => {
    await r("all", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 0, false, [[1,1,1,1],[1,1,1,1],[1,1,1,1]]);
});
test("all([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 0, true)", async () => {
    await r("all", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 0, true, [[[1,1,1,1],[1,1,1,1],[1,1,1,1]]]);
});
test("all([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 1, false)", async () => {
    await r("all", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 1, false, [[1,1,1,1],[1,1,1,1]]);
});
test("all([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 1, true)", async () => {
    await r("all", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 1, true, [[[1,1,1,1]],[[1,1,1,1]]]);
});
test("all([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 2, false)", async () => {
    await r("all", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 2, false, [[1,1,1],[1,1,1]]);
});
test("all([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 2, true)", async () => {
    await r("all", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 2, true, [[[1],[1],[1]],[[1],[1],[1]]]);
});
test("all([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [0,2], false)", async () => {
    await r("all", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [0,2], false, [1,1,1]);
});
test("all([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [0,2], true)", async () => {
    await r("all", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [0,2], true, [[[1],[1],[1]]]);
});
test("all([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [-1,-3], false)", async () => {
    await r("all", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [-1,-3], false, [1,1,1]);
});
test("all([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [-1,-3], true)", async () => {
    await r("all", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [-1,-3], true, [[[1],[1],[1]]]);
});
test("all([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [1,2], false)", async () => {
    await r("all", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [1,2], false, [1,1]);
});
test("all([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [1,2], true)", async () => {
    await r("all", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [1,2], true, [[[1]],[[1]]]);
});
test("all([[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], null, false)", async () => {
    await r("all", [[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], null, false, 1);
});
test("all([[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], null, true)", async () => {
    await r("all", [[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], null, true, [[[[1]]]]);
});
test("all([[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], 1, false)", async () => {
    await r("all", [[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], 1, false, [[[1,1],[1,1],[1,1]],[[1,1],[1,1],[1,1]]]);
});
test("all([[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], 1, true)", async () => {
    await r("all", [[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], 1, true, [[[[1,1],[1,1],[1,1]]],[[[1,1],[1,1],[1,1]]]]);
});
test("all([[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], [0,3], false)", async () => {
    await r("all", [[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], [0,3], false, [[1,1,1]]);
});
test("all([[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], [0,3], true)", async () => {
    await r("all", [[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], [0,3], true, [[[[1],[1],[1]]]]);
});
test("all([[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], [1,2], false)", async () => {
    await r("all", [[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], [1,2], false, [[1,1],[1,1]]);
});
test("all([[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], [1,2], true)", async () => {
    await r("all", [[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], [1,2], true, [[[[1,1]]],[[[1,1]]]]);
});
test("all([[0,1.5,0],[-2,0,0.5]], null, false)", async () => {
    await r("all", [[0,1.5,0],[-2,0,0.5]], null, false, 0);
});
test("all([[0,1.5,0],[-2,0,0.5]], 1, false)", async () => {
    await r("all", [[0,1.5,0],[-2,0,0.5]], 1, false, [0,0]);
});
test("any(-2.75, null, false)", async () => {
    await r("any", -2.75, null, false, 1);
});
test("any(-2.75, null, true)", async () => {
    await r("any", -2.75, null, true, 1);
});
test("any(-2.75, 0, false)", async () => {
    await r("any", -2.75, 0, false, 1);
});
test("any(-2.75, 0, true)", async () => {
    await r("any", -2.75, 0, true, 1);
});
test("any(-2.75, -1, false)", async () => {
    await r("any", -2.75, -1, false, 1);
});
test("any(-2.75, -1, true)", async () => {
    await r("any", -2.75, -1, true, 1);
});
test("any([-2.75,0.75,-1.25,2.25,0.25], null, false)", async () => {
    await r("any", [-2.75,0.75,-1.25,2.25,0.25], null, false, 1);
});
test("any([-2.75,0.75,-1.25,2.25,0.25], null, true)", async () => {
    await r("any", [-2.75,0.75,-1.25,2.25,0.25], null, true, [1]);
});
test("any([-2.75,0.75,-1.25,2.25,0.25], 0, false)", async () => {
    await r("any", [-2.75,0.75,-1.25,2.25,0.25], 0, false, 1);
});
test("any([-2.75,0.75,-1.25,2.25,0.25], 0, true)", async () => {
    await r("any", [-2.75,0.75,-1.25,2.25,0.25], 0, true, [1]);
});
test("any([-2.75,0.75,-1.25,2.25,0.25], -1, false)", async () => {
    await r("any", [-2.75,0.75,-1.25,2.25,0.25], -1, false, 1);
});
test("any([-2.75,0.75,-1.25,2.25,0.25], -1, true)", async () => {
    await r("any", [-2.75,0.75,-1.25,2.25,0.25], -1, true, [1]);
});
test("any([-2.75,0.75,-1.25,2.25,0.25], [0], false)", async () => {
    await r("any", [-2.75,0.75,-1.25,2.25,0.25], [0], false, 1);
});
test("any([-2.75,0.75,-1.25,2.25,0.25], [0], true)", async () => {
    await r("any", [-2.75,0.75,-1.25,2.25,0.25], [0], true, [1]);
});
test("any([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], null, false)", async () => {
    await r("any", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], null, false, 1);
});
test("any([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], null, true)", async () => {
    await r("any", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], null, true, [[1]]);
});
test("any([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], 0, false)", async () => {
    await r("any", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], 0, false, [1,1,1,1]);
});
test("any([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], 0, true)", async () => {
    await r("any", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], 0, true, [[1,1,1,1]]);
});
test("any([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], 1, false)", async () => {
    await r("any", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], 1, false, [1,1,1]);
});
test("any([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], 1, true)", async () => {
    await r("any", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], 1, true, [[1],[1],[1]]);
});
test("any([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], -1, false)", async () => {
    await r("any", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], -1, false, [1,1,1]);
});
test("any([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], -1, true)", async () => {
    await r("any", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], -1, true, [[1],[1],[1]]);
});
test("any([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [0,1], false)", async () => {
    await r("any", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [0,1], false, 1);
});
test("any([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [0,1], true)", async () => {
    await r("any", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [0,1], true, [[1]]);
});
test("any([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [1,0], false)", async () => {
    await r("any", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [1,0], false, 1);
});
test("any([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [1,0], true)", async () => {
    await r("any", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [1,0], true, [[1]]);
});
test("any([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [], false)", async () => {
    await r("any", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [], false, 1);
});
test("any([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [], true)", async () => {
    await r("any", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [], true, [[1]]);
});
test("any([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], null, false)", async () => {
    await r("any", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], null, false, 1);
});
test("any([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], null, true)", async () => {
    await r("any", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], null, true, [[[1]]]);
});
test("any([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 0, false)", async () => {
    await r("any", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 0, false, [[1,1,1,1],[1,1,1,1],[1,1,1,1]]);
});
test("any([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 0, true)", async () => {
    await r("any", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 0, true, [[[1,1,1,1],[1,1,1,1],[1,1,1,1]]]);
});
test("any([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 1, false)", async () => {
    await r("any", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 1, false, [[1,1,1,1],[1,1,1,1]]);
});
test("any([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 1, true)", async () => {
    await r("any", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 1, true, [[[1,1,1,1]],[[1,1,1,1]]]);
});
test("any([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 2, false)", async () => {
    await r("any", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 2, false, [[1,1,1],[1,1,1]]);
});
test("any([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 2, true)", async () => {
    await r("any", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 2, true, [[[1],[1],[1]],[[1],[1],[1]]]);
});
test("any([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [0,2], false)", async () => {
    await r("any", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [0,2], false, [1,1,1]);
});
test("any([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [0,2], true)", async () => {
    await r("any", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [0,2], true, [[[1],[1],[1]]]);
});
test("any([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [-1,-3], false)", async () => {
    await r("any", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [-1,-3], false, [1,1,1]);
});
test("any([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [-1,-3], true)", async () => {
    await r("any", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [-1,-3], true, [[[1],[1],[1]]]);
});
test("any([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [1,2], false)", async () => {
    await r("any", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [1,2], false, [1,1]);
});
test("any([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [1,2], true)", async () => {
    await r("any", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [1,2], true, [[[1]],[[1]]]);
});
test("any([[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], null, false)", async () => {
    await r("any", [[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], null, false, 1);
});
test("any([[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], null, true)", async () => {
    await r("any", [[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], null, true, [[[[1]]]]);
});
test("any([[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], 1, false)", async () => {
    await r("any", [[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], 1, false, [[[1,1],[1,1],[1,1]],[[1,1],[1,1],[1,1]]]);
});
test("any([[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], 1, true)", async () => {
    await r("any", [[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], 1, true, [[[[1,1],[1,1],[1,1]]],[[[1,1],[1,1],[1,1]]]]);
});
test("any([[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], [0,3], false)", async () => {
    await r("any", [[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], [0,3], false, [[1,1,1]]);
});
test("any([[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], [0,3], true)", async () => {
    await r("any", [[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], [0,3], true, [[[[1],[1],[1]]]]);
});
test("any([[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], [1,2], false)", async () => {
    await r("any", [[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], [1,2], false, [[1,1],[1,1]]);
});
test("any([[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], [1,2], true)", async () => {
    await r("any", [[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], [1,2], true, [[[[1,1]]],[[[1,1]]]]);
});
test("any([[0,1.5,0],[-2,0,0.5]], null, false)", async () => {
    await r("any", [[0,1.5,0],[-2,0,0.5]], null, false, 1);
});
test("any([[0,1.5,0],[-2,0,0.5]], 1, false)", async () => {
    await r("any", [[0,1.5,0],[-2,0,0.5]], 1, false, [1,1]);
});
test("mean(-2.75, null, false)", async () => {
    await r("mean", -2.75, null, false, -2.75);
});
test("mean(-2.75, null, false) gradient", async () => {
    await rb("mean", -2.75, null, false, 0.5);
});
test("mean(-2.75, null, true)", async () => {
    await r("mean", -2.75, null, true, -2.75);
});
test("mean(-2.75, null, true) gradient", async () => {
    await rb("mean", -2.75, null, true, 0.5);
});
test("mean(-2.75, 0, false)", async () => {
    await r("mean", -2.75, 0, false, -2.75);
});
test("mean(-2.75, 0, false) gradient", async () => {
    await rb("mean", -2.75, 0, false, 0.5);
});
test("mean(-2.75, 0, true)", async () => {
    await r("mean", -2.75, 0, true, -2.75);
});
test("mean(-2.75, 0, true) gradient", async () => {
    await rb("mean", -2.75, 0, true, 0.5);
});
test("mean(-2.75, -1, false)", async () => {
    await r("mean", -2.75, -1, false, -2.75);
});
test("mean(-2.75, -1, false) gradient", async () => {
    await rb("mean", -2.75, -1, false, 0.5);
});
test("mean(-2.75, -1, true)", async () => {
    await r("mean", -2.75, -1, true, -2.75);
});
test("mean(-2.75, -1, true) gradient", async () => {
    await rb("mean", -2.75, -1, true, 0.5);
});
test("mean([-2.75,0.75,-1.25,2.25,0.25], null, false)", async () => {
    await r("mean", [-2.75,0.75,-1.25,2.25,0.25], null, false, -0.15000000596046448);
});
test("mean([-2.75,0.75,-1.25,2.25,0.25], null, false) gradient", async () => {
    await rb("mean", [-2.75,0.75,-1.25,2.25,0.25], null, false, [0.10000000149011612,0.10000000149011612,0.10000000149011612,0.10000000149011612,0.10000000149011612]);
});
test("mean([-2.75,0.75,-1.25,2.25,0.25], null, true)", async () => {
    await r("mean", [-2.75,0.75,-1.25,2.25,0.25], null, true, [-0.15000000596046448]);
});
test("mean([-2.75,0.75,-1.25,2.25,0.25], null, true) gradient", async () => {
    await rb("mean", [-2.75,0.75,-1.25,2.25,0.25], null, true, [0.10000000149011612,0.10000000149011612,0.10000000149011612,0.10000000149011612,0.10000000149011612]);
});
test("mean([-2.75,0.75,-1.25,2.25,0.25], 0, false)", async () => {
    await r("mean", [-2.75,0.75,-1.25,2.25,0.25], 0, false, -0.15000000596046448);
});
test("mean([-2.75,0.75,-1.25,2.25,0.25], 0, false) gradient", async () => {
    await rb("mean", [-2.75,0.75,-1.25,2.25,0.25], 0, false, [0.10000000149011612,0.10000000149011612,0.10000000149011612,0.10000000149011612,0.10000000149011612]);
});
test("mean([-2.75,0.75,-1.25,2.25,0.25], 0, true)", async () => {
    await r("mean", [-2.75,0.75,-1.25,2.25,0.25], 0, true, [-0.15000000596046448]);
});
test("mean([-2.75,0.75,-1.25,2.25,0.25], 0, true) gradient", async () => {
    await rb("mean", [-2.75,0.75,-1.25,2.25,0.25], 0, true, [0.10000000149011612,0.10000000149011612,0.10000000149011612,0.10000000149011612,0.10000000149011612]);
});
test("mean([-2.75,0.75,-1.25,2.25,0.25], -1, false)", async () => {
    await r("mean", [-2.75,0.75,-1.25,2.25,0.25], -1, false, -0.15000000596046448);
});
test("mean([-2.75,0.75,-1.25,2.25,0.25], -1, false) gradient", async () => {
    await rb("mean", [-2.75,0.75,-1.25,2.25,0.25], -1, false, [0.10000000149011612,0.10000000149011612,0.10000000149011612,0.10000000149011612,0.10000000149011612]);
});
test("mean([-2.75,0.75,-1.25,2.25,0.25], -1, true)", async () => {
    await r("mean", [-2.75,0.75,-1.25,2.25,0.25], -1, true, [-0.15000000596046448]);
});
test("mean([-2.75,0.75,-1.25,2.25,0.25], -1, true) gradient", async () => {
    await rb("mean", [-2.75,0.75,-1.25,2.25,0.25], -1, true, [0.10000000149011612,0.10000000149011612,0.10000000149011612,0.10000000149011612,0.10000000149011612]);
});
test("mean([-2.75,0.75,-1.25,2.25,0.25], [0], false)", async () => {
    await r("mean", [-2.75,0.75,-1.25,2.25,0.25], [0], false, -0.15000000596046448);
});
test("mean([-2.75,0.75,-1.25,2.25,0.25], [0], false) gradient", async () => {
    await rb("mean", [-2.75,0.75,-1.25,2.25,0.25], [0], false, [0.10000000149011612,0.10000000149011612,0.10000000149011612,0.10000000149011612,0.10000000149011612]);
});
test("mean([-2.75,0.75,-1.25,2.25,0.25], [0], true)", async () => {
    await r("mean", [-2.75,0.75,-1.25,2.25,0.25], [0], true, [-0.15000000596046448]);
});
test("mean([-2.75,0.75,-1.25,2.25,0.25], [0], true) gradient", async () => {
    await rb("mean", [-2.75,0.75,-1.25,2.25,0.25], [0], true, [0.10000000149011612,0.10000000149011612,0.10000000149011612,0.10000000149011612,0.10000000149011612]);
});
test("mean([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], null, false)", async () => {
    await r("mean", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], null, false, -0.4583333432674408);
});
test("mean([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], null, false) gradient", async () => {
    await rb("mean", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], null, false, [[0.0416666679084301,0.0416666679084301,0.0416666679084301,0.0416666679084301],[0.0416666679084301,0.0416666679084301,0.0416666679084301,0.0416666679084301],[0.0416666679084301,0.0416666679084301,0.0416666679084301,0.0416666679084301]]);
});
test("mean([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], null, true)", async () => {
    await r("mean", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], null, true, [[-0.4583333432674408]]);
});
test("mean([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], null, true) gradient", async () => {
    await rb("mean", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], null, true, [[0.0416666679084301,0.0416666679084301,0.0416666679084301,0.0416666679084301],[0.0416666679084301,0.0416666679084301,0.0416666679084301,0.0416666679084301],[0.0416666679084301,0.0416666679084301,0.0416666679084301,0.0416666679084301]]);
});
test("mean([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], 0, false)", async () => {
    await r("mean", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], 0, false, [-1.5833333730697632,0.0833333358168602,-0.0833333358168602,-0.25]);
});
test("mean([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], 0, false) gradient", async () => {
    await rb("mean", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], 0, false, [[0.1666666716337204,0.25,0.3333333432674408,0.4166666567325592],[0.1666666716337204,0.25,0.3333333432674408,0.4166666567325592],[0.1666666716337204,0.25,0.3333333432674408,0.4166666567325592]]);
});
test("mean([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], 0, true)", async () => {
    await r("mean", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], 0, true, [[-1.5833333730697632,0.0833333358168602,-0.0833333358168602,-0.25]]);
});
test("mean([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], 0, true) gradient", async () => {
    await rb("mean", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], 0, true, [[0.1666666716337204,0.25,0.3333333432674408,0.4166666567325592],[0.1666666716337204,0.25,0.3333333432674408,0.4166666567325592],[0.1666666716337204,0.25,0.3333333432674408,0.4166666567325592]]);
});
test("mean([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], 1, false)", async () => {
    await r("mean", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], 1, false, [-0.25,0,-1.125]);
});
test("mean([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], 1, false) gradient", async () => {
    await rb("mean", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], 1, false, [[0.125,0.125,0.125,0.125],[0.1875,0.1875,0.1875,0.1875],[0.25,0.25,0.25,0.25]]);
});
test("mean([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], 1, true)", async () => {
    await r("mean", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], 1, true, [[-0.25],[0],[-1.125]]);
});
test("mean([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], 1, true) gradient", async () => {
    await rb("mean", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], 1, true, [[0.125,0.125,0.125,0.125],[0.1875,0.1875,0.1875,0.1875],[0.25,0.25,0.25,0.25]]);
});
test("mean([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], -1, false)", async () => {
    await r("mean", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], -1, false, [-0.25,0,-1.125]);
});
test("mean([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], -1, false) gradient", async () => {
    await rb("mean", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], -1, false, [[0.125,0.125,0.125,0.125],[0.1875,0.1875,0.1875,0.1875],[0.25,0.25,0.25,0.25]]);
});
test("mean([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], -1, true)", async () => {
    await r("mean", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], -1, true, [[-0.25],[0],[-1.125]]);
});
test("mean([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], -1, true) gradient", async () => {
    await rb("mean", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], -1, true, [[0.125,0.125,0.125,0.125],[0.1875,0.1875,0.1875,0.1875],[0.25,0.25,0.25,0.25]]);
});
test("mean([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [0,1], false)", async () => {
    await r("mean", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [0,1], false, -0.4583333432674408);
});
test("mean([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [0,1], false) gradient", async () => {
    await rb("mean", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [0,1], false, [[0.0416666679084301,0.0416666679084301,0.0416666679084301,0.0416666679084301],[0.0416666679084301,0.0416666679084301,0.0416666679084301,0.0416666679084301],[0.0416666679084301,0.0416666679084301,0.0416666679084301,0.0416666679084301]]);
});
test("mean([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [0,1], true)", async () => {
    await r("mean", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [0,1], true, [[-0.4583333432674408]]);
});
test("mean([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [0,1], true) gradient", async () => {
    await rb("mean", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [0,1], true, [[0.0416666679084301,0.0416666679084301,0.0416666679084301,0.0416666679084301],[0.0416666679084301,0.0416666679084301,0.0416666679084301,0.0416666679084301],[0.0416666679084301,0.0416666679084301,0.0416666679084301,0.0416666679084301]]);
});
test("mean([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [1,0], false)", async () => {
    await r("mean", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [1,0], false, -0.4583333432674408);
});
test("mean([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [1,0], false) gradient", async () => {
    await rb("mean", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [1,0], false, [[0.0416666679084301,0.0416666679084301,0.0416666679084301,0.0416666679084301],[0.0416666679084301,0.0416666679084301,0.0416666679084301,0.0416666679084301],[0.0416666679084301,0.0416666679084301,0.0416666679084301,0.0416666679084301]]);
});
test("mean([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [1,0], true)", async () => {
    await r("mean", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [1,0], true, [[-0.4583333432674408]]);
});
test("mean([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [1,0], true) gradient", async () => {
    await rb("mean", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [1,0], true, [[0.0416666679084301,0.0416666679084301,0.0416666679084301,0.0416666679084301],[0.0416666679084301,0.0416666679084301,0.0416666679084301,0.0416666679084301],[0.0416666679084301,0.0416666679084301,0.0416666679084301,0.0416666679084301]]);
});
test("mean([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [], false)", async () => {
    await r("mean", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [], false, -0.4583333432674408);
});
test("mean([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [], false) gradient", async () => {
    await rb("mean", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [], false, [[0.0416666679084301,0.0416666679084301,0.0416666679084301,0.0416666679084301],[0.0416666679084301,0.0416666679084301,0.0416666679084301,0.0416666679084301],[0.0416666679084301,0.0416666679084301,0.0416666679084301,0.0416666679084301]]);
});
test("mean([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [], true)", async () => {
    await r("mean", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [], true, [[-0.4583333432674408]]);
});
test("mean([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [], true) gradient", async () => {
    await rb("mean", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [], true, [[0.0416666679084301,0.0416666679084301,0.0416666679084301,0.0416666679084301],[0.0416666679084301,0.0416666679084301,0.0416666679084301,0.0416666679084301],[0.0416666679084301,0.0416666679084301,0.0416666679084301,0.0416666679084301]]);
});
test("mean([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], null, false)", async () => {
    await r("mean", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], null, false, -0.3125);
});
test("mean([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], null, false) gradient", async () => {
    await rb("mean", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], null, false, [[[0.02083333395421505,0.02083333395421505,0.02083333395421505,0.02083333395421505],[0.02083333395421505,0.02083333395421505,0.02083333395421505,0.02083333395421505],[0.02083333395421505,0.02083333395421505,0.02083333395421505,0.02083333395421505]],[[0.02083333395421505,0.02083333395421505,0.02083333395421505,0.02083333395421505],[0.02083333395421505,0.02083333395421505,0.02083333395421505,0.02083333395421505],[0.02083333395421505,0.02083333395421505,0.02083333395421505,0.02083333395421505]]]);
});
test("mean([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], null, true)", async () => {
    await r("mean", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], null, true, [[[-0.3125]]]);
});
test("mean([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], null, true) gradient", async () => {
    await rb("mean", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], null, true, [[[0.02083333395421505,0.02083333395421505,0.02083333395421505,0.02083333395421505],[0.02083333395421505,0.02083333395421505,0.02083333395421505,0.02083333395421505],[0.02083333395421505,0.02083333395421505,0.02083333395421505,0.02083333395421505]],[[0.02083333395421505,0.02083333395421505,0.02083333395421505,0.02083333395421505],[0.02083333395421505,0.02083333395421505,0.02083333395421505,0.02083333395421505],[0.02083333395421505,0.02083333395421505,0.02083333395421505,0.02083333395421505]]]);
});
test("mean([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 0, false)", async () => {
    await r("mean", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 0, false, [[-1,-0.25,0.5,1.25],[-0.75,0,0.75,-1.25],[-0.5,0.25,-1.75,-1]]);
});
test("mean([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 0, false) gradient", async () => {
    await rb("mean", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 0, false, [[[0.25,0.375,0.5,0.625],[0.25,0.375,0.5,0.625],[0.25,0.375,0.5,0.625]],[[0.25,0.375,0.5,0.625],[0.25,0.375,0.5,0.625],[0.25,0.375,0.5,0.625]]]);
});
test("mean([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 0, true)", async () => {
    await r("mean", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 0, true, [[[-1,-0.25,0.5,1.25],[-0.75,0,0.75,-1.25],[-0.5,0.25,-1.75,-1]]]);
});
test("mean([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 0, true) gradient", async () => {
    await rb("mean", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 0, true, [[[0.25,0.375,0.5,0.625],[0.25,0.375,0.5,0.625],[0.25,0.375,0.5,0.625]],[[0.25,0.375,0.5,0.625],[0.25,0.375,0.5,0.625],[0.25,0.375,0.5,0.625]]]);
});
test("mean([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 1, false)", async () => {
    await r("mean", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 1, false, [[-1.5833333730697632,0.0833333358168602,-0.0833333358168602,-0.25],[0.0833333358168602,-0.0833333358168602,-0.25,-0.4166666567325592]]);
});
test("mean([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 1, false) gradient", async () => {
    await rb("mean", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 1, false, [[[0.1666666716337204,0.25,0.3333333432674408,0.4166666567325592],[0.1666666716337204,0.25,0.3333333432674408,0.4166666567325592],[0.1666666716337204,0.25,0.3333333432674408,0.4166666567325592]],[[0.1666666716337204,0.25,0.3333333432674408,0.4166666567325592],[0.1666666716337204,0.25,0.3333333432674408,0.4166666567325592],[0.1666666716337204,0.25,0.3333333432674408,0.4166666567325592]]]);
});
test("mean([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 1, true)", async () => {
    await r("mean", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 1, true, [[[-1.5833333730697632,0.0833333358168602,-0.0833333358168602,-0.25]],[[0.0833333358168602,-0.0833333358168602,-0.25,-0.4166666567325592]]]);
});
test("mean([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 1, true) gradient", async () => {
    await rb("mean", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 1, true, [[[0.1666666716337204,0.25,0.3333333432674408,0.4166666567325592],[0.1666666716337204,0.25,0.3333333432674408,0.4166666567325592],[0.1666666716337204,0.25,0.3333333432674408,0.4166666567325592]],[[0.1666666716337204,0.25,0.3333333432674408,0.4166666567325592],[0.1666666716337204,0.25,0.3333333432674408,0.4166666567325592],[0.1666666716337204,0.25,0.3333333432674408,0.4166666567325592]]]);
});
test("mean([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 2, false)", async () => {
    await r("mean", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 2, false, [[-0.25,0,-1.125],[0.5,-0.625,-0.375]]);
});
test("mean([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 2, false) gradient", async () => {
    await rb("mean", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 2, false, [[[0.125,0.125,0.125,0.125],[0.1875,0.1875,0.1875,0.1875],[0.25,0.25,0.25,0.25]],[[0.3125,0.3125,0.3125,0.3125],[0.125,0.125,0.125,0.125],[0.1875,0.1875,0.1875,0.1875]]]);
});
test("mean([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 2, true)", async () => {
    await r("mean", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 2, true, [[[-0.25],[0],[-1.125]],[[0.5],[-0.625],[-0.375]]]);
});
test("mean([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 2, true) gradient", async () => {
    await rb("mean", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 2, true, [[[0.125,0.125,0.125,0.125],[0.1875,0.1875,0.1875,0.1875],[0.25,0.25,0.25,0.25]],[[0.3125,0.3125,0.3125,0.3125],[0.125,0.125,0.125,0.125],[0.1875,0.1875,0.1875,0.1875]]]);
});
test("mean([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [0,2], false)", async () => {
    await r("mean", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [0,2], false, [0.125,-0.3125,-0.75]);
});
test("mean([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [0,2], false) gradient", async () => {
    await rb("mean", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [0,2], false, [[[0.0625,0.0625,0.0625,0.0625],[0.09375,0.09375,0.09375,0.09375],[0.125,0.125,0.125,0.125]],[[0.0625,0.0625,0.0625,0.0625],[0.09375,0.09375,0.09375,0.09375],[0.125,0.125,0.125,0.125]]]);
});
test("mean([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [0,2], true)", async () => {
    await r("mean", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [0,2], true, [[[0.125],[-0.3125],[-0.75]]]);
});
test("mean([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [0,2], true) gradient", async () => {
    await rb("mean", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [0,2], true, [[[0.0625,0.0625,0.0625,0.0625],[0.09375,0.09375,0.09375,0.09375],[0.125,0.125,0.125,0.125]],[[0.0625,0.0625,0.0625,0.0625],[0.09375,0.09375,0.09375,0.09375],[0.125,0.125,0.125,0.125]]]);
});
test("mean([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [-1,-3], false)", async () => {
    await r("mean", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [-1,-3], false, [0.125,-0.3125,-0.75]);
});
test("mean([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [-1,-3], false) gradient", async () => {
    await rb("mean", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [-1,-3], false, [[[0.0625,0.0625,0.0625,0.0625],[0.09375,0.09375,0.09375,0.09375],[0.125,0.125,0.125,0.125]],[[0.0625,0.0625,0.0625,0.0625],[0.09375,0.09375,0.09375,0.09375],[0.125,0.125,0.125,0.125]]]);
});
test("mean([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [-1,-3], true)", async () => {
    await r("mean", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [-1,-3], true, [[[0.125],[-0.3125],[-0.75]]]);
});
test("mean([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [-1,-3], true) gradient", async () => {
    await rb("mean", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [-1,-3], true, [[[0.0625,0.0625,0.0625,0.0625],[0.09375,0.09375,0.09375,0.09375],[0.125,0.125,0.125,0.125]],[[0.0625,0.0625,0.0625,0.0625],[0.09375,0.09375,0.09375,0.09375],[0.125,0.125,0.125,0.125]]]);
});
test("mean([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [1,2], false)", async () => {
    await r("mean", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [1,2], false, [-0.4583333432674408,-0.1666666716337204]);
});
test("mean([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [1,2], false) gradient", async () => {
    await rb("mean", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [1,2], false, [[[0.0416666679084301,0.0416666679084301,0.0416666679084301,0.0416666679084301],[0.0416666679084301,0.0416666679084301,0.0416666679084301,0.0416666679084301],[0.0416666679084301,0.0416666679084301,0.0416666679084301,0.0416666679084301]],[[0.0625,0.0625,0.0625,0.0625],[0.0625,0.0625,0.0625,0.0625],[0.0625,0.0625,0.0625,0.0625]]]);
});
test("mean([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [1,2], true)", async () => {
    await r("mean", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [1,2], true, [[[-0.4583333432674408]],[[-0.1666666716337204]]]);
});
test("mean([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [1,2], true) gradient", async () => {
    await rb("mean", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [1,2], true, [[[0.0416666679084301,0.0416666679084301,0.0416666679084301,0.0416666679084301],[0.0416666679084301,0.0416666679084301,0.0416666679084301,0.0416666679084301],[0.0416666679084301,0.0416666679084301,0.0416666679084301,0.0416666679084301]],[[0.0625,0.0625,0.0625,0.0625],[0.0625,0.0625,0.0625,0.0625],[0.0625,0.0625,0.0625,0.0625]]]);
});
test("mean([[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], null, false)", async () => {
    await r("mean", [[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], null, false, -0.4583333432674408);
});
test("mean([[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], null, false) gradient", async () => {
    await rb("mean", [[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], null, false, [[[[0.0416666679084301,0.0416666679084301],[0.0416666679084301,0.0416666679084301],[0.0416666679084301,0.0416666679084301]]],[[[0.0416666679084301,0.0416666679084301],[0.0416666679084301,0.0416666679084301],[0.0416666679084301,0.0416666679084301]]]]);
});
test("mean([[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], null, true)", async () => {
    await r("mean", [[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], null, true, [[[[-0.4583333432674408]]]]);
});
test("mean([[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], null, true) gradient", async () => {
    await rb("mean", [[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], null, true, [[[[0.0416666679084301,0.0416666679084301],[0.0416666679084301,0.0416666679084301],[0.0416666679084301,0.0416666679084301]]],[[[0.0416666679084301,0.0416666679084301],[0.0416666679084301,0.0416666679084301],[0.0416666679084301,0.0416666679084301]]]]);
});
test("mean([[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], 1, false)", async () => {
    await r("mean", [[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], 1, false, [[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]],[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]);
});
test("mean([[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], 1, false) gradient", async () => {
    await rb("mean", [[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], 1, false, [[[[0.5,0.75],[1,1.25],[0.5,0.75]]],[[[1,1.25],[0.5,0.75],[1,1.25]]]]);
});
test("mean([[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], 1, true)", async () => {
    await r("mean", [[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], 1, true, [[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]]);
});
test("mean([[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], 1, true) gradient", async () => {
    await rb("mean", [[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], 1, true, [[[[0.5,0.75],[1,1.25],[0.5,0.75]]],[[[1,1.25],[0.5,0.75],[1,1.25]]]]);
});
test("mean([[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], [0,3], false)", async () => {
    await r("mean", [[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], [0,3], false, [[-0.125,0,-1.25]]);
});
test("mean([[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], [0,3], false) gradient", async () => {
    await rb("mean", [[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], [0,3], false, [[[[0.125,0.125],[0.1875,0.1875],[0.25,0.25]]],[[[0.125,0.125],[0.1875,0.1875],[0.25,0.25]]]]);
});
test("mean([[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], [0,3], true)", async () => {
    await r("mean", [[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], [0,3], true, [[[[-0.125],[0],[-1.25]]]]);
});
test("mean([[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], [0,3], true) gradient", async () => {
    await rb("mean", [[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], [0,3], true, [[[[0.125,0.125],[0.1875,0.1875],[0.25,0.25]]],[[[0.125,0.125],[0.1875,0.1875],[0.25,0.25]]]]);
});
test("mean([[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], [1,2], false)", async () => {
    await r("mean", [[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], [1,2], false, [[-1.25,0.4166666567325592],[-0.4166666567325592,-0.5833333134651184]]);
});
test("mean([[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], [1,2], false) gradient", async () => {
    await rb("mean", [[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], [1,2], false, [[[[0.1666666716337204,0.25],[0.1666666716337204,0.25],[0.1666666716337204,0.25]]],[[[0.3333333432674408,0.4166666567325592],[0.3333333432674408,0.4166666567325592],[0.3333333432674408,0.4166666567325592]]]]);
});
test("mean([[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], [1,2], true)", async () => {
    await r("mean", [[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], [1,2], true, [[[[-1.25,0.4166666567325592]]],[[[-0.4166666567325592,-0.5833333134651184]]]]);
});
test("mean([[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], [1,2], true) gradient", async () => {
    await rb("mean", [[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], [1,2], true, [[[[0.1666666716337204,0.25],[0.1666666716337204,0.25],[0.1666666716337204,0.25]]],[[[0.3333333432674408,0.4166666567325592],[0.3333333432674408,0.4166666567325592],[0.3333333432674408,0.4166666567325592]]]]);
});
test("mean([[0,1.5,0],[-2,0,0.5]], null, false)", async () => {
    await r("mean", [[0,1.5,0],[-2,0,0.5]], null, false, 0);
});
test("mean([[0,1.5,0],[-2,0,0.5]], null, false) gradient", async () => {
    await rb("mean", [[0,1.5,0],[-2,0,0.5]], null, false, [[0.0833333358168602,0.0833333358168602,0.0833333358168602],[0.0833333358168602,0.0833333358168602,0.0833333358168602]]);
});
test("mean([[0,1.5,0],[-2,0,0.5]], 1, false)", async () => {
    await r("mean", [[0,1.5,0],[-2,0,0.5]], 1, false, [0.5,-0.5]);
});
test("mean([[0,1.5,0],[-2,0,0.5]], 1, false) gradient", async () => {
    await rb("mean", [[0,1.5,0],[-2,0,0.5]], 1, false, [[0.1666666716337204,0.1666666716337204,0.1666666716337204],[0.25,0.25,0.25]]);
});
test("norm(-2.75, null, false)", async () => {
    await r("norm", -2.75, null, false, 2.75);
});
test("norm(-2.75, null, false) gradient", async () => {
    await rb("norm", -2.75, null, false, -0.5);
});
test("norm(-2.75, null, true)", async () => {
    await r("norm", -2.75, null, true, 2.75);
});
test("norm(-2.75, null, true) gradient", async () => {
    await rb("norm", -2.75, null, true, -0.5);
});
test("norm(-2.75, 0, false)", async () => {
    await r("norm", -2.75, 0, false, 2.75);
});
test("norm(-2.75, 0, false) gradient", async () => {
    await rb("norm", -2.75, 0, false, -0.5);
});
test("norm(-2.75, 0, true)", async () => {
    await r("norm", -2.75, 0, true, 2.75);
});
test("norm(-2.75, 0, true) gradient", async () => {
    await rb("norm", -2.75, 0, true, -0.5);
});
test("norm(-2.75, -1, false)", async () => {
    await r("norm", -2.75, -1, false, 2.75);
});
test("norm(-2.75, -1, false) gradient", async () => {
    await rb("norm", -2.75, -1, false, -0.5);
});
test("norm(-2.75, -1, true)", async () => {
    await r("norm", -2.75, -1, true, 2.75);
});
test("norm(-2.75, -1, true) gradient", async () => {
    await rb("norm", -2.75, -1, true, -0.5);
});
test("norm([-2.75,0.75,-1.25,2.25,0.25], null, false)", async () => {
    await r("norm", [-2.75,0.75,-1.25,2.25,0.25], null, false, 3.848701000213623);
});
test("norm([-2.75,0.75,-1.25,2.25,0.25], null, false) gradient", async () => {
    await rb("norm", [-2.75,0.75,-1.25,2.25,0.25], null, false, [-0.35726338624954224,0.09743547439575195,-0.16239245235919952,0.29230642318725586,0.032478488981723785]);
});
test("norm([-2.75,0.75,-1.25,2.25,0.25], null, true)", async () => {
    await r("norm", [-2.75,0.75,-1.25,2.25,0.25], null, true, [3.848701000213623]);
});
test("norm([-2.75,0.75,-1.25,2.25,0.25], null, true) gradient", async () => {
    await rb("norm", [-2.75,0.75,-1.25,2.25,0.25], null, true, [-0.35726338624954224,0.09743547439575195,-0.16239245235919952,0.29230642318725586,0.032478488981723785]);
});
test("norm([-2.75,0.75,-1.25,2.25,0.25], 0, false)", async () => {
    await r("norm", [-2.75,0.75,-1.25,2.25,0.25], 0, false, 3.848701000213623);
});
test("norm([-2.75,0.75,-1.25,2.25,0.25], 0, false) gradient", async () => {
    await rb("norm", [-2.75,0.75,-1.25,2.25,0.25], 0, false, [-0.35726338624954224,0.09743547439575195,-0.16239245235919952,0.29230642318725586,0.032478488981723785]);
});
test("norm([-2.75,0.75,-1.25,2.25,0.25], 0, true)", async () => {
    await r("norm", [-2.75,0.75,-1.25,2.25,0.25], 0, true, [3.848701000213623]);
});
test("norm([-2.75,0.75,-1.25,2.25,0.25], 0, true) gradient", async () => {
    await rb("norm", [-2.75,0.75,-1.25,2.25,0.25], 0, true, [-0.35726338624954224,0.09743547439575195,-0.16239245235919952,0.29230642318725586,0.032478488981723785]);
});
test("norm([-2.75,0.75,-1.25,2.25,0.25], -1, false)", async () => {
    await r("norm", [-2.75,0.75,-1.25,2.25,0.25], -1, false, 3.848701000213623);
});
test("norm([-2.75,0.75,-1.25,2.25,0.25], -1, false) gradient", async () => {
    await rb("norm", [-2.75,0.75,-1.25,2.25,0.25], -1, false, [-0.35726338624954224,0.09743547439575195,-0.16239245235919952,0.29230642318725586,0.032478488981723785]);
});
test("norm([-2.75,0.75,-1.25,2.25,0.25], -1, true)", async () => {
    await r("norm", [-2.75,0.75,-1.25,2.25,0.25], -1, true, [3.848701000213623]);
});
test("norm([-2.75,0.75,-1.25,2.25,0.25], -1, true) gradient", async () => {
    await rb("norm", [-2.75,0.75,-1.25,2.25,0.25], -1, true, [-0.35726338624954224,0.09743547439575195,-0.16239245235919952,0.29230642318725586,0.032478488981723785]);
});
test("norm([-2.75,0.75,-1.25,2.25,0.25], [0], false)", async () => {
    await r("norm", [-2.75,0.75,-1.25,2.25,0.25], [0], false, 3.848701000213623);
});
test("norm([-2.75,0.75,-1.25,2.25,0.25], [0], false) gradient", async () => {
    await rb("norm", [-2.75,0.75,-1.25,2.25,0.25], [0], false, [-0.35726338624954224,0.09743547439575195,-0.16239245235919952,0.29230642318725586,0.032478488981723785]);
});
test("norm([-2.75,0.75,-1.25,2.25,0.25], [0], true)", async () => {
    await r("norm", [-2.75,0.75,-1.25,2.25,0.25], [0], true, [3.848701000213623]);
});
test("norm([-2.75,0.75,-1.25,2.25,0.25], [0], true) gradient", async () => {
    await rb("norm", [-2.75,0.75,-1.25,2.25,0.25], [0], true, [-0.35726338624954224,0.09743547439575195,-0.16239245235919952,0.29230642318725586,0.032478488981723785]);
});
test("norm([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], null, false)", async () => {
    await r("norm", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], null, false, 5.979130268096924);
});
test("norm([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], null, false) gradient", async () => {
    await rb("norm", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], null, false, [[-0.22996655106544495,0.06271815299987793,-0.10453025251626968,0.1881544589996338],[0.020906049758195877,-0.14634235203266144,0.14634235203266144,-0.020906049758195877],[-0.1881544589996338,0.10453025251626968,-0.06271815299987793,-0.22996655106544495]]);
});
test("norm([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], null, true)", async () => {
    await r("norm", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], null, true, [[5.979130268096924]]);
});
test("norm([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], null, true) gradient", async () => {
    await rb("norm", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], null, true, [[-0.22996655106544495,0.06271815299987793,-0.10453025251626968,0.1881544589996338],[0.020906049758195877,-0.14634235203266144,0.14634235203266144,-0.020906049758195877],[-0.1881544589996338,0.10453025251626968,-0.06271815299987793,-0.22996655106544495]]);
});
test("norm([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], 0, false)", async () => {
    await r("norm", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], 0, false, [3.5619516372680664,2.2776083946228027,2.2776083946228027,3.5619516372680664]);
});
test("norm([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], 0, false) gradient", async () => {
    await rb("norm", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], 0, false, [[-0.3860243260860443,0.2469695806503296,-0.5488212704658508,0.7895952463150024],[0.035093121230602264,-0.576262354850769,0.768349826335907,-0.08773280680179596],[-0.315838098526001,0.4116159677505493,-0.32929277420043945,-0.965060830116272]]);
});
test("norm([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], 0, true)", async () => {
    await r("norm", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], 0, true, [[3.5619516372680664,2.2776083946228027,2.2776083946228027,3.5619516372680664]]);
});
test("norm([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], 0, true) gradient", async () => {
    await rb("norm", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], 0, true, [[-0.3860243260860443,0.2469695806503296,-0.5488212704658508,0.7895952463150024],[0.035093121230602264,-0.576262354850769,0.768349826335907,-0.08773280680179596],[-0.315838098526001,0.4116159677505493,-0.32929277420043945,-0.965060830116272]]);
});
test("norm([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], 1, false)", async () => {
    await r("norm", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], 1, false, [3.8405728340148926,2.5,3.8405728340148926]);
});
test("norm([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], 1, false) gradient", async () => {
    await rb("norm", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], 1, false, [[-0.35801950097084045,0.09764168411493301,-0.16273614764213562,0.29292505979537964],[0.07500000298023224,-0.5249999761581421,0.5249999761581421,-0.07500000298023224],[-0.5858501195907593,0.32547229528427124,-0.19528336822986603,-0.7160390019416809]]);
});
test("norm([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], 1, true)", async () => {
    await r("norm", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], 1, true, [[3.8405728340148926],[2.5],[3.8405728340148926]]);
});
test("norm([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], 1, true) gradient", async () => {
    await rb("norm", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], 1, true, [[-0.35801950097084045,0.09764168411493301,-0.16273614764213562,0.29292505979537964],[0.07500000298023224,-0.5249999761581421,0.5249999761581421,-0.07500000298023224],[-0.5858501195907593,0.32547229528427124,-0.19528336822986603,-0.7160390019416809]]);
});
test("norm([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], -1, false)", async () => {
    await r("norm", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], -1, false, [3.8405728340148926,2.5,3.8405728340148926]);
});
test("norm([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], -1, false) gradient", async () => {
    await rb("norm", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], -1, false, [[-0.35801950097084045,0.09764168411493301,-0.16273614764213562,0.29292505979537964],[0.07500000298023224,-0.5249999761581421,0.5249999761581421,-0.07500000298023224],[-0.5858501195907593,0.32547229528427124,-0.19528336822986603,-0.7160390019416809]]);
});
test("norm([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], -1, true)", async () => {
    await r("norm", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], -1, true, [[3.8405728340148926],[2.5],[3.8405728340148926]]);
});
test("norm([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], -1, true) gradient", async () => {
    await rb("norm", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], -1, true, [[-0.35801950097084045,0.09764168411493301,-0.16273614764213562,0.29292505979537964],[0.07500000298023224,-0.5249999761581421,0.5249999761581421,-0.07500000298023224],[-0.5858501195907593,0.32547229528427124,-0.19528336822986603,-0.7160390019416809]]);
});
test("norm([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [0,1], false)", async () => {
    await r("norm", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [0,1], false, 5.979130268096924);
});
test("norm([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [0,1], false) gradient", async () => {
    await rb("norm", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [0,1], false, [[-0.22996655106544495,0.06271815299987793,-0.10453025251626968,0.1881544589996338],[0.020906049758195877,-0.14634235203266144,0.14634235203266144,-0.020906049758195877],[-0.1881544589996338,0.10453025251626968,-0.06271815299987793,-0.22996655106544495]]);
});
test("norm([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [0,1], true)", async () => {
    await r("norm", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [0,1], true, [[5.979130268096924]]);
});
test("norm([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [0,1], true) gradient", async () => {
    await rb("norm", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [0,1], true, [[-0.22996655106544495,0.06271815299987793,-0.10453025251626968,0.1881544589996338],[0.020906049758195877,-0.14634235203266144,0.14634235203266144,-0.020906049758195877],[-0.1881544589996338,0.10453025251626968,-0.06271815299987793,-0.22996655106544495]]);
});
test("norm([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [1,0], false)", async () => {
    await r("norm", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [1,0], false, 5.979130268096924);
});
test("norm([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [1,0], false) gradient", async () => {
    await rb("norm", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [1,0], false, [[-0.22996655106544495,0.06271815299987793,-0.10453025251626968,0.1881544589996338],[0.020906049758195877,-0.14634235203266144,0.14634235203266144,-0.020906049758195877],[-0.1881544589996338,0.10453025251626968,-0.06271815299987793,-0.22996655106544495]]);
});
test("norm([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [1,0], true)", async () => {
    await r("norm", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [1,0], true, [[5.979130268096924]]);
});
test("norm([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [1,0], true) gradient", async () => {
    await rb("norm", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [1,0], true, [[-0.22996655106544495,0.06271815299987793,-0.10453025251626968,0.1881544589996338],[0.020906049758195877,-0.14634235203266144,0.14634235203266144,-0.020906049758195877],[-0.1881544589996338,0.10453025251626968,-0.06271815299987793,-0.22996655106544495]]);
});
test("norm([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [], false)", async () => {
    await r("norm", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [], false, 5.979130268096924);
});
test("norm([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [], false) gradient", async () => {
    await rb("norm", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [], false, [[-0.22996655106544495,0.06271815299987793,-0.10453025251626968,0.1881544589996338],[0.020906049758195877,-0.14634235203266144,0.14634235203266144,-0.020906049758195877],[-0.1881544589996338,0.10453025251626968,-0.06271815299987793,-0.22996655106544495]]);
});
test("norm([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [], true)", async () => {
    await r("norm", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [], true, [[5.979130268096924]]);
});
test("norm([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [], true) gradient", async () => {
    await rb("norm", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [], true, [[-0.22996655106544495,0.06271815299987793,-0.10453025251626968,0.1881544589996338],[0.020906049758195877,-0.14634235203266144,0.14634235203266144,-0.020906049758195877],[-0.1881544589996338,0.10453025251626968,-0.06271815299987793,-0.22996655106544495]]);
});
test("norm([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], null, false)", async () => {
    await r("norm", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], null, false, 8.03118896484375);
});
test("norm([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], null, false) gradient", async () => {
    await rb("norm", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], null, false, [[[-0.17120753228664398,0.04669296368956566,-0.07782160490751266,0.14007888734340668],[0.015564320608973503,-0.10895024240016937,0.10895024240016937,-0.015564320608973503],[-0.14007888734340668,0.07782160490751266,-0.04669296368956566,-0.17120753228664398]],[[0.04669296368956566,-0.07782160490751266,0.14007888734340668,0.015564320608973503],[-0.10895024240016937,0.10895024240016937,-0.015564320608973503,-0.14007888734340668],[0.07782160490751266,-0.04669296368956566,-0.17120753228664398,0.04669296368956566]]]);
});
test("norm([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], null, true)", async () => {
    await r("norm", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], null, true, [[[8.03118896484375]]]);
});
test("norm([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], null, true) gradient", async () => {
    await rb("norm", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], null, true, [[[-0.17120753228664398,0.04669296368956566,-0.07782160490751266,0.14007888734340668],[0.015564320608973503,-0.10895024240016937,0.10895024240016937,-0.015564320608973503],[-0.14007888734340668,0.07782160490751266,-0.04669296368956566,-0.17120753228664398]],[[0.04669296368956566,-0.07782160490751266,0.14007888734340668,0.015564320608973503],[-0.10895024240016937,0.10895024240016937,-0.015564320608973503,-0.14007888734340668],[0.07782160490751266,-0.04669296368956566,-0.17120753228664398,0.04669296368956566]]]);
});
test("norm([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 0, false)", async () => {
    await r("norm", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 0, false, [[2.8504385948181152,1.457737922668457,2.5739076137542725,2.2638463973999023],[1.7677669525146484,2.4748737812042236,1.7677669525146484,2.2638463973999023],[2.5739076137542725,1.457737922668457,2.8504385948181152,2.8504385948181152]]);
});
test("norm([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 0, false) gradient", async () => {
    await rb("norm", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 0, false, [[[-0.4823819100856781,0.3858718276023865,-0.4856429100036621,1.2423546314239502],[0.0707106813788414,-0.5303300619125366,0.9899494647979736,-0.13803941011428833],[-0.4370786249637604,0.643119752407074,-0.26311740279197693,-1.2059547901153564]],[[0.13155870139598846,-0.643119752407074,0.8741572499275208,0.13803941011428833],[-0.4949747323989868,0.5303300619125366,-0.1414213627576828,-1.2423546314239502],[0.24282145500183105,-0.3858718276023865,-0.9647638201713562,0.32889676094055176]]]);
});
test("norm([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 0, true)", async () => {
    await r("norm", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 0, true, [[[2.8504385948181152,1.457737922668457,2.5739076137542725,2.2638463973999023],[1.7677669525146484,2.4748737812042236,1.7677669525146484,2.2638463973999023],[2.5739076137542725,1.457737922668457,2.8504385948181152,2.8504385948181152]]]);
});
test("norm([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 0, true) gradient", async () => {
    await rb("norm", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 0, true, [[[-0.4823819100856781,0.3858718276023865,-0.4856429100036621,1.2423546314239502],[0.0707106813788414,-0.5303300619125366,0.9899494647979736,-0.13803941011428833],[-0.4370786249637604,0.643119752407074,-0.26311740279197693,-1.2059547901153564]],[[0.13155870139598846,-0.643119752407074,0.8741572499275208,0.13803941011428833],[-0.4949747323989868,0.5303300619125366,-0.1414213627576828,-1.2423546314239502],[0.24282145500183105,-0.3858718276023865,-0.9647638201713562,0.32889676094055176]]]);
});
test("norm([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 1, false)", async () => {
    await r("norm", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 1, false, [[3.5619516372680664,2.2776083946228027,2.2776083946228027,3.5619516372680664],[2.2776083946228027,2.2776083946228027,3.5619516372680664,2.384848117828369]]);
});
test("norm([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 1, false) gradient", async () => {
    await rb("norm", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 1, false, [[[-0.3860243260860443,0.2469695806503296,-0.5488212704658508,0.7895952463150024],[0.035093121230602264,-0.576262354850769,0.768349826335907,-0.08773280680179596],[-0.315838098526001,0.4116159677505493,-0.32929277420043945,-0.965060830116272]],[[0.16464638710021973,-0.4116159677505493,0.631676197052002,0.13103559613227844],[-0.3841749131679535,0.576262354850769,-0.07018624246120453,-1.1793203353881836],[0.2744106352329254,-0.2469695806503296,-0.7720486521720886,0.3931067883968353]]]);
});
test("norm([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 1, true)", async () => {
    await r("norm", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 1, true, [[[3.5619516372680664,2.2776083946228027,2.2776083946228027,3.5619516372680664]],[[2.2776083946228027,2.2776083946228027,3.5619516372680664,2.384848117828369]]]);
});
test("norm([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 1, true) gradient", async () => {
    await rb("norm", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 1, true, [[[-0.3860243260860443,0.2469695806503296,-0.5488212704658508,0.7895952463150024],[0.035093121230602264,-0.576262354850769,0.768349826335907,-0.08773280680179596],[-0.315838098526001,0.4116159677505493,-0.32929277420043945,-0.965060830116272]],[[0.16464638710021973,-0.4116159677505493,0.631676197052002,0.13103559613227844],[-0.3841749131679535,0.576262354850769,-0.07018624246120453,-1.1793203353881836],[0.2744106352329254,-0.2469695806503296,-0.7720486521720886,0.3931067883968353]]]);
});
test("norm([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 2, false)", async () => {
    await r("norm", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 2, false, [[3.8405728340148926,2.5,3.8405728340148926],[2.692582368850708,3.3541018962860107,3.2015621662139893]]);
});
test("norm([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 2, false) gradient", async () => {
    await rb("norm", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 2, false, [[[-0.35801950097084045,0.09764168411493301,-0.16273614764213562,0.29292505979537964],[0.07500000298023224,-0.5249999761581421,0.5249999761581421,-0.07500000298023224],[-0.5858501195907593,0.32547229528427124,-0.19528336822986603,-0.7160390019416809]],[[0.34817877411842346,-0.5802979469299316,1.0445363521575928,0.11605958640575409],[-0.26087459921836853,0.26087459921836853,-0.03726780042052269,-0.3354102075099945],[0.2928257882595062,-0.1756954789161682,-0.644216775894165,0.1756954789161682]]]);
});
test("norm([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 2, true)", async () => {
    await r("norm", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 2, true, [[[3.8405728340148926],[2.5],[3.8405728340148926]],[[2.692582368850708],[3.3541018962860107],[3.2015621662139893]]]);
});
test("norm([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 2, true) gradient", async () => {
    await rb("norm", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 2, true, [[[-0.35801950097084045,0.09764168411493301,-0.16273614764213562,0.29292505979537964],[0.07500000298023224,-0.5249999761581421,0.5249999761581421,-0.07500000298023224],[-0.5858501195907593,0.32547229528427124,-0.19528336822986603,-0.7160390019416809]],[[0.34817877411842346,-0.5802979469299316,1.0445363521575928,0.11605958640575409],[-0.26087459921836853,0.26087459921836853,-0.03726780042052269,-0.3354102075099945],[0.2928257882595062,-0.1756954789161682,-0.644216775894165,0.1756954789161682]]]);
});
test("norm([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [0,2], false)", async () => {
    await r("norm", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [0,2], false, [4.690415859222412,4.183300018310547,5]);
});
test("norm([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [0,2], false) gradient", async () => {
    await rb("norm", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [0,2], false, [[[-0.29315099120140076,0.07995026558637619,-0.13325044512748718,0.23985080420970917],[0.04482107236981392,-0.3137475252151489,0.3137475252151489,-0.04482107236981392],[-0.44999998807907104,0.25,-0.15000000596046448,-0.550000011920929]],[[0.07995026558637619,-0.13325044512748718,0.23985080420970917,0.026650089770555496],[-0.3137475252151489,0.3137475252151489,-0.04482107236981392,-0.40338966250419617],[0.25,-0.15000000596046448,-0.550000011920929,0.15000000596046448]]]);
});
test("norm([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [0,2], true)", async () => {
    await r("norm", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [0,2], true, [[[4.690415859222412],[4.183300018310547],[5]]]);
});
test("norm([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [0,2], true) gradient", async () => {
    await rb("norm", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [0,2], true, [[[-0.29315099120140076,0.07995026558637619,-0.13325044512748718,0.23985080420970917],[0.04482107236981392,-0.3137475252151489,0.3137475252151489,-0.04482107236981392],[-0.44999998807907104,0.25,-0.15000000596046448,-0.550000011920929]],[[0.07995026558637619,-0.13325044512748718,0.23985080420970917,0.026650089770555496],[-0.3137475252151489,0.3137475252151489,-0.04482107236981392,-0.40338966250419617],[0.25,-0.15000000596046448,-0.550000011920929,0.15000000596046448]]]);
});
test("norm([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [-1,-3], false)", async () => {
    await r("norm", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [-1,-3], false, [4.690415859222412,4.183300018310547,5]);
});
test("norm([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [-1,-3], false) gradient", async () => {
    await rb("norm", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [-1,-3], false, [[[-0.29315099120140076,0.07995026558637619,-0.13325044512748718,0.23985080420970917],[0.04482107236981392,-0.3137475252151489,0.3137475252151489,-0.04482107236981392],[-0.44999998807907104,0.25,-0.15000000596046448,-0.550000011920929]],[[0.07995026558637619,-0.13325044512748718,0.23985080420970917,0.026650089770555496],[-0.3137475252151489,0.3137475252151489,-0.04482107236981392,-0.40338966250419617],[0.25,-0.15000000596046448,-0.550000011920929,0.15000000596046448]]]);
});
test("norm([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [-1,-3], true)", async () => {
    await r("norm", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [-1,-3], true, [[[4.690415859222412],[4.183300018310547],[5]]]);
});
test("norm([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [-1,-3], true) gradient", async () => {
    await rb("norm", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [-1,-3], true, [[[-0.29315099120140076,0.07995026558637619,-0.13325044512748718,0.23985080420970917],[0.04482107236981392,-0.3137475252151489,0.3137475252151489,-0.04482107236981392],[-0.44999998807907104,0.25,-0.15000000596046448,-0.550000011920929]],[[0.07995026558637619,-0.13325044512748718,0.23985080420970917,0.026650089770555496],[-0.3137475252151489,0.3137475252151489,-0.04482107236981392,-0.40338966250419617],[0.25,-0.15000000596046448,-0.550000011920929,0.15000000596046448]]]);
});
test("norm([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [1,2], false)", async () => {
    await r("norm", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [1,2], false, [5.979130268096924,5.361902713775635]);
});
test("norm([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [1,2], false) gradient", async () => {
    await rb("norm", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [1,2], false, [[[-0.22996655106544495,0.06271815299987793,-0.10453025251626968,0.1881544589996338],[0.020906049758195877,-0.14634235203266144,0.14634235203266144,-0.020906049758195877],[-0.1881544589996338,0.10453025251626968,-0.06271815299987793,-0.22996655106544495]],[[0.10490679740905762,-0.1748446524143219,0.31472036242485046,0.03496893122792244],[-0.24478250741958618,0.24478250741958618,-0.03496893122792244,-0.31472036242485046],[0.1748446524143219,-0.10490679740905762,-0.38465821743011475,0.10490679740905762]]]);
});
test("norm([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [1,2], true)", async () => {
    await r("norm", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [1,2], true, [[[5.979130268096924]],[[5.361902713775635]]]);
});
test("norm([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [1,2], true) gradient", async () => {
    await rb("norm", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [1,2], true, [[[-0.22996655106544495,0.06271815299987793,-0.10453025251626968,0.1881544589996338],[0.020906049758195877,-0.14634235203266144,0.14634235203266144,-0.020906049758195877],[-0.1881544589996338,0.10453025251626968,-0.06271815299987793,-0.22996655106544495]],[[0.10490679740905762,-0.1748446524143219,0.31472036242485046,0.03496893122792244],[-0.24478250741958618,0.24478250741958618,-0.03496893122792244,-0.31472036242485046],[0.1748446524143219,-0.10490679740905762,-0.38465821743011475,0.10490679740905762]]]);
});
test("norm([[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], null, false)", async () => {
    await r("norm", [[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], null, false, 5.979130268096924);
});
test("norm([[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], null, false) gradient", async () => {
    await rb("norm", [[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], null, false, [[[[-0.22996655106544495,0.06271815299987793],[-0.10453025251626968,0.1881544589996338],[0.020906049758195877,-0.14634235203266144]]],[[[0.14634235203266144,-0.020906049758195877],[-0.1881544589996338,0.10453025251626968],[-0.06271815299987793,-0.22996655106544495]]]]);
});
test("norm([[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], null, true)", async () => {
    await r("norm", [[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], null, true, [[[[5.979130268096924]]]]);
});
test("norm([[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], null, true) gradient", async () => {
    await rb("norm", [[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], null, true, [[[[-0.22996655106544495,0.06271815299987793],[-0.10453025251626968,0.1881544589996338],[0.020906049758195877,-0.14634235203266144]]],[[[0.14634235203266144,-0.020906049758195877],[-0.1881544589996338,0.10453025251626968],[-0.06271815299987793,-0.22996655106544495]]]]);
});
test("norm([[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], 1, false)", async () => {
    await r("norm", [[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], 1, false, [[[2.75,0.75],[1.25,2.25],[0.25,1.75]],[[1.75,0.25],[2.25,1.25],[0.75,2.75]]]);
});
test("norm([[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], 1, false) gradient", async () => {
    await rb("norm", [[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], 1, false, [[[[-0.5,0.75],[-1,1.25],[0.5,-0.75]]],[[[1,-1.25],[-0.5,0.75],[-1,-1.25]]]]);
});
test("norm([[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], 1, true)", async () => {
    await r("norm", [[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], 1, true, [[[[2.75,0.75],[1.25,2.25],[0.25,1.75]]],[[[1.75,0.25],[2.25,1.25],[0.75,2.75]]]]);
});
test("norm([[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], 1, true) gradient", async () => {
    await rb("norm", [[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], 1, true, [[[[-0.5,0.75],[-1,1.25],[0.5,-0.75]]],[[[1,-1.25],[-0.5,0.75],[-1,-1.25]]]]);
});
test("norm([[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], [0,3], false)", async () => {
    await r("norm", [[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], [0,3], false, [[3.3541018962860107,3.640054941177368,3.3541018962860107]]);
});
test("norm([[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], [0,3], false) gradient", async () => {
    await rb("norm", [[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], [0,3], false, [[[[-0.4099458158016205,0.11180339753627777],[-0.25755104422569275,0.46359187364578247],[0.07453560084104538,-0.5217491984367371]]],[[[0.26087459921836853,-0.03726780042052269],[-0.46359187364578247,0.25755104422569275],[-0.22360679507255554,-0.819891631603241]]]]);
});
test("norm([[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], [0,3], true)", async () => {
    await r("norm", [[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], [0,3], true, [[[[3.3541018962860107],[3.640054941177368],[3.3541018962860107]]]]);
});
test("norm([[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], [0,3], true) gradient", async () => {
    await rb("norm", [[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], [0,3], true, [[[[-0.4099458158016205,0.11180339753627777],[-0.25755104422569275,0.46359187364578247],[0.07453560084104538,-0.5217491984367371]]],[[[0.26087459921836853,-0.03726780042052269],[-0.46359187364578247,0.25755104422569275],[-0.22360679507255554,-0.819891631603241]]]]);
});
test("norm([[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], [1,2], false)", async () => {
    await r("norm", [[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], [1,2], false, [[3.0310888290405273,2.9474565982818604],[2.9474565982818604,3.0310888290405273]]);
});
test("norm([[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], [1,2], false) gradient", async () => {
    await rb("norm", [[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], [1,2], false, [[[[-0.4536323547363281,0.19084250926971436],[-0.20619653165340424,0.5725275278091431],[0.04123930633068085,-0.4452991783618927]]],[[[0.5937322378158569,-0.10309826582670212],[-0.7633700370788574,0.5154913067817688],[-0.25445666909217834,-1.1340808868408203]]]]);
});
test("norm([[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], [1,2], true)", async () => {
    await r("norm", [[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], [1,2], true, [[[[3.0310888290405273,2.9474565982818604]]],[[[2.9474565982818604,3.0310888290405273]]]]);
});
test("norm([[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], [1,2], true) gradient", async () => {
    await rb("norm", [[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], [1,2], true, [[[[-0.4536323547363281,0.19084250926971436],[-0.20619653165340424,0.5725275278091431],[0.04123930633068085,-0.4452991783618927]]],[[[0.5937322378158569,-0.10309826582670212],[-0.7633700370788574,0.5154913067817688],[-0.25445666909217834,-1.1340808868408203]]]]);
});
test("norm([[0,1.5,0],[-2,0,0.5]], null, false)", async () => {
    await r("norm", [[0,1.5,0],[-2,0,0.5]], null, false, 2.5495097637176514);
});
test("norm([[0,1.5,0],[-2,0,0.5]], null, false) gradient", async () => {
    await rb("norm", [[0,1.5,0],[-2,0,0.5]], null, false, [[0,0.2941741943359375,0],[-0.3922322690486908,0,0.0980580672621727]]);
});
test("norm([[0,1.5,0],[-2,0,0.5]], 1, false)", async () => {
    await r("norm", [[0,1.5,0],[-2,0,0.5]], 1, false, [1.5,2.0615527629852295]);
});
test("norm([[0,1.5,0],[-2,0,0.5]], 1, false) gradient", async () => {
    await rb("norm", [[0,1.5,0],[-2,0,0.5]], 1, false, [[0,0.5,0],[-0.7276068925857544,0,0.1819017231464386]]);
});
test("prod(-2.75, null, false)", async () => {
    await r("prod", -2.75, null, false, -2.75);
});
test("prod(-2.75, null, false) gradient", async () => {
    await rb("prod", -2.75, null, false, 0.5);
});
test("prod(-2.75, null, true)", async () => {
    await r("prod", -2.75, null, true, -2.75);
});
test("prod(-2.75, null, true) gradient", async () => {
    await rb("prod", -2.75, null, true, 0.5);
});
test("prod(-2.75, 0, false)", async () => {
    await r("prod", -2.75, 0, false, -2.75);
});
test("prod(-2.75, 0, false) gradient", async () => {
    await rb("prod", -2.75, 0, false, 0.5);
});
test("prod(-2.75, 0, true)", async () => {
    await r("prod", -2.75, 0, true, -2.75);
});
test("prod(-2.75, 0, true) gradient", async () => {
    await rb("prod", -2.75, 0, true, 0.5);
});
test("prod(-2.75, -1, false)", async () => {
    await r("prod", -2.75, -1, false, -2.75);
});
test("prod(-2.75, -1, false) gradient", async () => {
    await rb("prod", -2.75, -1, false, 0.5);
});
test("prod(-2.75, -1, true)", async () => {
    await r("prod", -2.75, -1, true, -2.75);
});
test("prod(-2.75, -1, true) gradient", async () => {
    await rb("prod", -2.75, -1, true, 0.5);
});
test("prod([-2.75,0.75,-1.25,2.25,0.25], null, false)", async () => {
    await r("prod", [-2.75,0.75,-1.25,2.25,0.25], null, false, 1.4501953125);
});
test("prod([-2.75,0.75,-1.25,2.25,0.25], null, false) gradient", async () => {
    await rb("prod", [-2.75,0.75,-1.25,2.25,0.25], null, false, [-0.263671875,0.966796875,-0.580078125,0.322265625,2.900390625]);
});
test("prod([-2.75,0.75,-1.25,2.25,0.25], null, true)", async () => {
    await r("prod", [-2.75,0.75,-1.25,2.25,0.25], null, true, [1.4501953125]);
});
test("prod([-2.75,0.75,-1.25,2.25,0.25], null, true) gradient", async () => {
    await rb("prod", [-2.75,0.75,-1.25,2.25,0.25], null, true, [-0.263671875,0.966796875,-0.580078125,0.322265625,2.900390625]);
});
test("prod([-2.75,0.75,-1.25,2.25,0.25], 0, false)", async () => {
    await r("prod", [-2.75,0.75,-1.25,2.25,0.25], 0, false, 1.4501953125);
});
test("prod([-2.75,0.75,-1.25,2.25,0.25], 0, false) gradient", async () => {
    await rb("prod", [-2.75,0.75,-1.25,2.25,0.25], 0, false, [-0.263671875,0.966796875,-0.580078125,0.322265625,2.900390625]);
});
test("prod([-2.75,0.75,-1.25,2.25,0.25], 0, true)", async () => {
    await r("prod", [-2.75,0.75,-1.25,2.25,0.25], 0, true, [1.4501953125]);
});
test("prod([-2.75,0.75,-1.25,2.25,0.25], 0, true) gradient", async () => {
    await rb("prod", [-2.75,0.75,-1.25,2.25,0.25], 0, true, [-0.263671875,0.966796875,-0.580078125,0.322265625,2.900390625]);
});
test("prod([-2.75,0.75,-1.25,2.25,0.25], -1, false)", async () => {
    await r("prod", [-2.75,0.75,-1.25,2.25,0.25], -1, false, 1.4501953125);
});
test("prod([-2.75,0.75,-1.25,2.25,0.25], -1, false) gradient", async () => {
    await rb("prod", [-2.75,0.75,-1.25,2.25,0.25], -1, false, [-0.263671875,0.966796875,-0.580078125,0.322265625,2.900390625]);
});
test("prod([-2.75,0.75,-1.25,2.25,0.25], -1, true)", async () => {
    await r("prod", [-2.75,0.75,-1.25,2.25,0.25], -1, true, [1.4501953125]);
});
test("prod([-2.75,0.75,-1.25,2.25,0.25], -1, true) gradient", async () => {
    await rb("prod", [-2.75,0.75,-1.25,2.25,0.25], -1, true, [-0.263671875,0.966796875,-0.580078125,0.322265625,2.900390625]);
});
test("prod([-2.75,0.75,-1.25,2.25,0.25], [0], false)", async () => {
    await r("prod", [-2.75,0.75,-1.25,2.25,0.25], [0], false, 1.4501953125);
});
test("prod([-2.75,0.75,-1.25,2.25,0.25], [0], false) gradient", async () => {
    await rb("prod", [-2.75,0.75,-1.25,2.25,0.25], [0], false, [-0.263671875,0.966796875,-0.580078125,0.322265625,2.900390625]);
});
test("prod([-2.75,0.75,-1.25,2.25,0.25], [0], true)", async () => {
    await r("prod", [-2.75,0.75,-1.25,2.25,0.25], [0], true, [1.4501953125]);
});
test("prod([-2.75,0.75,-1.25,2.25,0.25], [0], true) gradient", async () => {
    await rb("prod", [-2.75,0.75,-1.25,2.25,0.25], [0], true, [-0.263671875,0.966796875,-0.580078125,0.322265625,2.900390625]);
});
test("prod([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], null, false)", async () => {
    await r("prod", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], null, false, -6.440640926361084);
});
test("prod([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], null, false) gradient", async () => {
    await rb("prod", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], null, false, [[1.1710256338119507,-4.293760776519775,2.576256275177002,-1.4312535524368286],[-12.881281852722168,1.840183138847351,-1.840183138847351,12.881281852722168],[1.4312535524368286,-2.576256275177002,4.293760776519775,1.1710256338119507]]);
});
test("prod([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], null, true)", async () => {
    await r("prod", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], null, true, [[-6.440640926361084]]);
});
test("prod([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], null, true) gradient", async () => {
    await rb("prod", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], null, true, [[1.1710256338119507,-4.293760776519775,2.576256275177002,-1.4312535524368286],[-12.881281852722168,1.840183138847351,-1.840183138847351,12.881281852722168],[1.4312535524368286,-2.576256275177002,4.293760776519775,1.1710256338119507]]);
});
test("prod([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], 0, false)", async () => {
    await r("prod", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], 0, false, [1.546875,-1.640625,1.640625,1.546875]);
});
test("prod([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], 0, false) gradient", async () => {
    await rb("prod", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], 0, false, [[-0.28125,-1.640625,-1.3125,0.859375],[3.09375,0.703125,0.9375,-7.734375],[-0.34375,-0.984375,-2.1875,-0.703125]]);
});
test("prod([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], 0, true)", async () => {
    await r("prod", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], 0, true, [[1.546875,-1.640625,1.640625,1.546875]]);
});
test("prod([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], 0, true) gradient", async () => {
    await rb("prod", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], 0, true, [[-0.28125,-1.640625,-1.3125,0.859375],[3.09375,0.703125,0.9375,-7.734375],[-0.34375,-0.984375,-2.1875,-0.703125]]);
});
test("prod([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], 1, false)", async () => {
    await r("prod", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], 1, false, [5.80078125,0.19140625,-5.80078125]);
});
test("prod([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], 1, false) gradient", async () => {
    await rb("prod", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], 1, false, [[-1.0546875,3.8671875,-2.3203125,1.2890625],[0.57421875,-0.08203125,0.08203125,-0.57421875],[2.578125,-4.640625,7.734375,2.109375]]);
});
test("prod([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], 1, true)", async () => {
    await r("prod", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], 1, true, [[5.80078125],[0.19140625],[-5.80078125]]);
});
test("prod([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], 1, true) gradient", async () => {
    await rb("prod", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], 1, true, [[-1.0546875,3.8671875,-2.3203125,1.2890625],[0.57421875,-0.08203125,0.08203125,-0.57421875],[2.578125,-4.640625,7.734375,2.109375]]);
});
test("prod([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], -1, false)", async () => {
    await r("prod", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], -1, false, [5.80078125,0.19140625,-5.80078125]);
});
test("prod([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], -1, false) gradient", async () => {
    await rb("prod", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], -1, false, [[-1.0546875,3.8671875,-2.3203125,1.2890625],[0.57421875,-0.08203125,0.08203125,-0.57421875],[2.578125,-4.640625,7.734375,2.109375]]);
});
test("prod([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], -1, true)", async () => {
    await r("prod", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], -1, true, [[5.80078125],[0.19140625],[-5.80078125]]);
});
test("prod([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], -1, true) gradient", async () => {
    await rb("prod", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], -1, true, [[-1.0546875,3.8671875,-2.3203125,1.2890625],[0.57421875,-0.08203125,0.08203125,-0.57421875],[2.578125,-4.640625,7.734375,2.109375]]);
});
test("prod([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [0,1], false)", async () => {
    await r("prod", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [0,1], false, -6.440640926361084);
});
test("prod([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [0,1], false) gradient", async () => {
    await rb("prod", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [0,1], false, [[1.1710256338119507,-4.293760776519775,2.576256275177002,-1.4312535524368286],[-12.881281852722168,1.840183138847351,-1.840183138847351,12.881281852722168],[1.4312535524368286,-2.576256275177002,4.293760776519775,1.1710256338119507]]);
});
test("prod([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [0,1], true)", async () => {
    await r("prod", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [0,1], true, [[-6.440640926361084]]);
});
test("prod([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [0,1], true) gradient", async () => {
    await rb("prod", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [0,1], true, [[1.1710256338119507,-4.293760776519775,2.576256275177002,-1.4312535524368286],[-12.881281852722168,1.840183138847351,-1.840183138847351,12.881281852722168],[1.4312535524368286,-2.576256275177002,4.293760776519775,1.1710256338119507]]);
});
test("prod([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [1,0], false)", async () => {
    await r("prod", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [1,0], false, -6.440640926361084);
});
test("prod([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [1,0], false) gradient", async () => {
    await rb("prod", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [1,0], false, [[1.1710256338119507,-4.293760776519775,2.576256275177002,-1.4312535524368286],[-12.881281852722168,1.840183138847351,-1.840183138847351,12.881281852722168],[1.4312535524368286,-2.576256275177002,4.293760776519775,1.1710256338119507]]);
});
test("prod([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [1,0], true)", async () => {
    await r("prod", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [1,0], true, [[-6.440640926361084]]);
});
test("prod([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [1,0], true) gradient", async () => {
    await rb("prod", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [1,0], true, [[1.1710256338119507,-4.293760776519775,2.576256275177002,-1.4312535524368286],[-12.881281852722168,1.840183138847351,-1.840183138847351,12.881281852722168],[1.4312535524368286,-2.576256275177002,4.293760776519775,1.1710256338119507]]);
});
test("prod([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [], false)", async () => {
    await r("prod", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [], false, -6.440640926361084);
});
test("prod([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [], false) gradient", async () => {
    await rb("prod", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [], false, [[1.1710256338119507,-4.293760776519775,2.576256275177002,-1.4312535524368286],[-12.881281852722168,1.840183138847351,-1.840183138847351,12.881281852722168],[1.4312535524368286,-2.576256275177002,4.293760776519775,1.1710256338119507]]);
});
test("prod([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [], true)", async () => {
    await r("prod", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [], true, [[-6.440640926361084]]);
});
test("prod([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [], true) gradient", async () => {
    await rb("prod", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [], true, [[1.1710256338119507,-4.293760776519775,2.576256275177002,-1.4312535524368286],[-12.881281852722168,1.840183138847351,-1.840183138847351,12.881281852722168],[1.4312535524368286,-2.576256275177002,4.293760776519775,1.1710256338119507]]);
});
test("prod([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], null, false)", async () => {
    await r("prod", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], null, false, -11.313233375549316);
});
test("prod([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], null, false) gradient", async () => {
    await rb("prod", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], null, false, [[[2.0569515228271484,-7.5421552658081055,4.525293350219727,-2.514051914215088],[-22.62646484375,3.2323522567749023,-3.2323522567749023,22.62646484375],[2.514051914215088,-4.525293350219727,7.5421552658081055,2.0569515228271484]],[[-7.542155742645264,4.525293350219727,-2.514051914215088,-22.626466751098633],[3.2323524951934814,-3.2323524951934814,22.626466751098633,2.514051914215088],[-4.525292873382568,7.5421552658081055,2.0569512844085693,-7.5421552658081055]]]);
});
test("prod([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], null, true)", async () => {
    await r("prod", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], null, true, [[[-11.313233375549316]]]);
});
test("prod([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], null, true) gradient", async () => {
    await rb("prod", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], null, true, [[[2.0569515228271484,-7.5421552658081055,4.525293350219727,-2.514051914215088],[-22.62646484375,3.2323522567749023,-3.2323522567749023,22.62646484375],[2.514051914215088,-4.525293350219727,7.5421552658081055,2.0569515228271484]],[[-7.542155742645264,4.525293350219727,-2.514051914215088,-22.626466751098633],[3.2323524951934814,-3.2323524951934814,22.626466751098633,2.514051914215088],[-4.525292873382568,7.5421552658081055,2.0569512844085693,-7.5421552658081055]]]);
});
test("prod([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 0, false)", async () => {
    await r("prod", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 0, false, [[-2.0625,-0.9375,-2.8125,0.5625],[-0.4375,-3.0625,-0.4375,0.5625],[-2.8125,-0.9375,2.0625,-2.0625]]);
});
test("prod([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 0, false) gradient", async () => {
    await rb("prod", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 0, false, [[[0.375,-0.9375,2.25,0.3125],[-0.875,1.3125,-0.25,-2.8125],[0.625,-0.5625,-2.75,0.9375]],[[-1.375,0.5625,-1.25,2.8125],[0.125,-1.3125,1.75,-0.3125],[-1.125,0.9375,-0.75,-3.4375]]]);
});
test("prod([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 0, true)", async () => {
    await r("prod", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 0, true, [[[-2.0625,-0.9375,-2.8125,0.5625],[-0.4375,-3.0625,-0.4375,0.5625],[-2.8125,-0.9375,2.0625,-2.0625]]]);
});
test("prod([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 0, true) gradient", async () => {
    await rb("prod", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 0, true, [[[0.375,-0.9375,2.25,0.3125],[-0.875,1.3125,-0.25,-2.8125],[0.625,-0.5625,-2.75,0.9375]],[[-1.375,0.5625,-1.25,2.8125],[0.125,-1.3125,1.75,-0.3125],[-1.125,0.9375,-0.75,-3.4375]]]);
});
test("prod([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 1, false)", async () => {
    await r("prod", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 1, false, [[1.546875,-1.640625,1.640625,1.546875],[-1.640625,1.640625,1.546875,-0.421875]]);
});
test("prod([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 1, false) gradient", async () => {
    await rb("prod", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 1, false, [[[-0.28125,-1.640625,-1.3125,0.859375],[3.09375,0.703125,0.9375,-7.734375],[-0.34375,-0.984375,-2.1875,-0.703125]],[[-1.09375,-0.984375,0.6875,-2.109375],[0.46875,0.703125,-6.1875,0.234375],[-0.65625,-1.640625,-0.5625,-0.703125]]]);
});
test("prod([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 1, true)", async () => {
    await r("prod", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 1, true, [[[1.546875,-1.640625,1.640625,1.546875]],[[-1.640625,1.640625,1.546875,-0.421875]]]);
});
test("prod([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 1, true) gradient", async () => {
    await rb("prod", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 1, true, [[[-0.28125,-1.640625,-1.3125,0.859375],[3.09375,0.703125,0.9375,-7.734375],[-0.34375,-0.984375,-2.1875,-0.703125]],[[-1.09375,-0.984375,0.6875,-2.109375],[0.46875,0.703125,-6.1875,0.234375],[-0.65625,-1.640625,-0.5625,-0.703125]]]);
});
test("prod([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 2, false)", async () => {
    await r("prod", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 2, false, [[5.80078125,0.19140625,-5.80078125],[-0.52734375,-1.72265625,1.93359375]]);
});
test("prod([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 2, false) gradient", async () => {
    await rb("prod", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 2, false, [[[-1.0546875,3.8671875,-2.3203125,1.2890625],[0.57421875,-0.08203125,0.08203125,-0.57421875],[2.578125,-4.640625,7.734375,2.109375]],[[-0.87890625,0.52734375,-0.29296875,-2.63671875],[0.4921875,-0.4921875,3.4453125,0.3828125],[1.16015625,-1.93359375,-0.52734375,1.93359375]]]);
});
test("prod([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 2, true)", async () => {
    await r("prod", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 2, true, [[[5.80078125],[0.19140625],[-5.80078125]],[[-0.52734375],[-1.72265625],[1.93359375]]]);
});
test("prod([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 2, true) gradient", async () => {
    await rb("prod", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 2, true, [[[-1.0546875,3.8671875,-2.3203125,1.2890625],[0.57421875,-0.08203125,0.08203125,-0.57421875],[2.578125,-4.640625,7.734375,2.109375]],[[-0.87890625,0.52734375,-0.29296875,-2.63671875],[0.4921875,-0.4921875,3.4453125,0.3828125],[1.16015625,-1.93359375,-0.52734375,1.93359375]]]);
});
test("prod([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [0,2], false)", async () => {
    await r("prod", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [0,2], false, [-3.0590057373046875,-0.3297271728515625,-11.216354370117188]);
});
test("prod([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [0,2], false) gradient", async () => {
    await rb("prod", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [0,2], false, [[[0.556182861328125,-2.039337158203125,1.223602294921875,-0.679779052734375],[-0.9891815185546875,0.1413116455078125,-0.1413116455078125,0.9891815185546875],[4.98504638671875,-8.97308349609375,14.95513916015625,4.07867431640625]],[[-2.039337158203125,1.223602294921875,-0.679779052734375,-6.118011474609375],[0.1413116455078125,-0.1413116455078125,0.9891815185546875,0.1099090576171875],[-8.97308349609375,14.95513916015625,4.07867431640625,-14.95513916015625]]]);
});
test("prod([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [0,2], true)", async () => {
    await r("prod", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [0,2], true, [[[-3.0590057373046875],[-0.3297271728515625],[-11.216354370117188]]]);
});
test("prod([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [0,2], true) gradient", async () => {
    await rb("prod", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [0,2], true, [[[0.556182861328125,-2.039337158203125,1.223602294921875,-0.679779052734375],[-0.9891815185546875,0.1413116455078125,-0.1413116455078125,0.9891815185546875],[4.98504638671875,-8.97308349609375,14.95513916015625,4.07867431640625]],[[-2.039337158203125,1.223602294921875,-0.679779052734375,-6.118011474609375],[0.1413116455078125,-0.1413116455078125,0.9891815185546875,0.1099090576171875],[-8.97308349609375,14.95513916015625,4.07867431640625,-14.95513916015625]]]);
});
test("prod([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [-1,-3], false)", async () => {
    await r("prod", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [-1,-3], false, [-3.0590057373046875,-0.3297271728515625,-11.216354370117188]);
});
test("prod([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [-1,-3], false) gradient", async () => {
    await rb("prod", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [-1,-3], false, [[[0.556182861328125,-2.039337158203125,1.223602294921875,-0.679779052734375],[-0.9891815185546875,0.1413116455078125,-0.1413116455078125,0.9891815185546875],[4.98504638671875,-8.97308349609375,14.95513916015625,4.07867431640625]],[[-2.039337158203125,1.223602294921875,-0.679779052734375,-6.118011474609375],[0.1413116455078125,-0.1413116455078125,0.9891815185546875,0.1099090576171875],[-8.97308349609375,14.95513916015625,4.07867431640625,-14.95513916015625]]]);
});
test("prod([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [-1,-3], true)", async () => {
    await r("prod", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [-1,-3], true, [[[-3.0590057373046875],[-0.3297271728515625],[-11.216354370117188]]]);
});
test("prod([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [-1,-3], true) gradient", async () => {
    await rb("prod", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [-1,-3], true, [[[0.556182861328125,-2.039337158203125,1.223602294921875,-0.679779052734375],[-0.9891815185546875,0.1413116455078125,-0.1413116455078125,0.9891815185546875],[4.98504638671875,-8.97308349609375,14.95513916015625,4.07867431640625]],[[-2.039337158203125,1.223602294921875,-0.679779052734375,-6.118011474609375],[0.1413116455078125,-0.1413116455078125,0.9891815185546875,0.1099090576171875],[-8.97308349609375,14.95513916015625,4.07867431640625,-14.95513916015625]]]);
});
test("prod([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [1,2], false)", async () => {
    await r("prod", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [1,2], false, [-6.440640926361084,1.7565383911132812]);
});
test("prod([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [1,2], false) gradient", async () => {
    await rb("prod", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [1,2], false, [[[1.1710256338119507,-4.293760776519775,2.576256275177002,-1.4312535524368286],[-12.881281852722168,1.840183138847351,-1.840183138847351,12.881281852722168],[1.4312535524368286,-2.576256275177002,4.293760776519775,1.1710256338119507]],[[1.7565383911132812,-1.0539231300354004,0.5855128169059753,5.269615173339844],[-0.7528021931648254,0.7528021931648254,-5.269615173339844,-0.5855128169059753],[1.0539230108261108,-1.7565382719039917,-0.47905591130256653,1.7565382719039917]]]);
});
test("prod([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [1,2], true)", async () => {
    await r("prod", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [1,2], true, [[[-6.440640926361084]],[[1.7565383911132812]]]);
});
test("prod([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [1,2], true) gradient", async () => {
    await rb("prod", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [1,2], true, [[[1.1710256338119507,-4.293760776519775,2.576256275177002,-1.4312535524368286],[-12.881281852722168,1.840183138847351,-1.840183138847351,12.881281852722168],[1.4312535524368286,-2.576256275177002,4.293760776519775,1.1710256338119507]],[[1.7565383911132812,-1.0539231300354004,0.5855128169059753,5.269615173339844],[-0.7528021931648254,0.7528021931648254,-5.269615173339844,-0.5855128169059753],[1.0539230108261108,-1.7565382719039917,-0.47905591130256653,1.7565382719039917]]]);
});
test("prod([[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], null, false)", async () => {
    await r("prod", [[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], null, false, -6.440640926361084);
});
test("prod([[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], null, false) gradient", async () => {
    await rb("prod", [[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], null, false, [[[[1.1710256338119507,-4.293760776519775],[2.576256275177002,-1.4312535524368286],[-12.881281852722168,1.840183138847351]]],[[[-1.840183138847351,12.881281852722168],[1.4312535524368286,-2.576256275177002],[4.293760776519775,1.1710256338119507]]]]);
});
test("prod([[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], null, true)", async () => {
    await r("prod", [[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], null, true, [[[[-6.440640926361084]]]]);
});
test("prod([[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], null, true) gradient", async () => {
    await rb("prod", [[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], null, true, [[[[1.1710256338119507,-4.293760776519775],[2.576256275177002,-1.4312535524368286],[-12.881281852722168,1.840183138847351]]],[[[-1.840183138847351,12.881281852722168],[1.4312535524368286,-2.576256275177002],[4.293760776519775,1.1710256338119507]]]]);
});
test("prod([[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], 1, false)", async () => {
    await r("prod", [[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], 1, false, [[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]],[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]);
});
test("prod([[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], 1, false) gradient", async () => {
    await rb("prod", [[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], 1, false, [[[[0.5,0.75],[1,1.25],[0.5,0.75]]],[[[1,1.25],[0.5,0.75],[1,1.25]]]]);
});
test("prod([[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], 1, true)", async () => {
    await r("prod", [[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], 1, true, [[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]]);
});
test("prod([[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], 1, true) gradient", async () => {
    await rb("prod", [[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], 1, true, [[[[0.5,0.75],[1,1.25],[0.5,0.75]]],[[[1,1.25],[0.5,0.75],[1,1.25]]]]);
});
test("prod([[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], [0,3], false)", async () => {
    await r("prod", [[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], [0,3], false, [[0.90234375,7.91015625,-0.90234375]]);
});
test("prod([[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], [0,3], false) gradient", async () => {
    await rb("prod", [[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], [0,3], false, [[[[-0.1640625,0.6015625],[-4.74609375,2.63671875],[-3.609375,0.515625]]],[[[0.2578125,-1.8046875],[-2.63671875,4.74609375],[1.203125,0.328125]]]]);
});
test("prod([[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], [0,3], true)", async () => {
    await r("prod", [[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], [0,3], true, [[[[0.90234375],[7.91015625],[-0.90234375]]]]);
});
test("prod([[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], [0,3], true) gradient", async () => {
    await rb("prod", [[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], [0,3], true, [[[[-0.1640625,0.6015625],[-4.74609375,2.63671875],[-3.609375,0.515625]]],[[[0.2578125,-1.8046875],[-2.63671875,4.74609375],[1.203125,0.328125]]]]);
});
test("prod([[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], [1,2], false)", async () => {
    await r("prod", [[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], [1,2], false, [[0.859375,-2.953125],[2.953125,0.859375]]);
});
test("prod([[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], [1,2], false) gradient", async () => {
    await rb("prod", [[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], [1,2], false, [[[[-0.15625,-2.953125],[-0.34375,-0.984375],[1.71875,1.265625]]],[[[1.6875,-4.296875],[-1.3125,0.859375],[-3.9375,-0.390625]]]]);
});
test("prod([[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], [1,2], true)", async () => {
    await r("prod", [[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], [1,2], true, [[[[0.859375,-2.953125]]],[[[2.953125,0.859375]]]]);
});
test("prod([[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], [1,2], true) gradient", async () => {
    await rb("prod", [[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], [1,2], true, [[[[-0.15625,-2.953125],[-0.34375,-0.984375],[1.71875,1.265625]]],[[[1.6875,-4.296875],[-1.3125,0.859375],[-3.9375,-0.390625]]]]);
});
test("sum(-2.75, null, false)", async () => {
    await r("sum", -2.75, null, false, -2.75);
});
test("sum(-2.75, null, false) gradient", async () => {
    await rb("sum", -2.75, null, false, 0.5);
});
test("sum(-2.75, null, true)", async () => {
    await r("sum", -2.75, null, true, -2.75);
});
test("sum(-2.75, null, true) gradient", async () => {
    await rb("sum", -2.75, null, true, 0.5);
});
test("sum(-2.75, 0, false)", async () => {
    await r("sum", -2.75, 0, false, -2.75);
});
test("sum(-2.75, 0, false) gradient", async () => {
    await rb("sum", -2.75, 0, false, 0.5);
});
test("sum(-2.75, 0, true)", async () => {
    await r("sum", -2.75, 0, true, -2.75);
});
test("sum(-2.75, 0, true) gradient", async () => {
    await rb("sum", -2.75, 0, true, 0.5);
});
test("sum(-2.75, -1, false)", async () => {
    await r("sum", -2.75, -1, false, -2.75);
});
test("sum(-2.75, -1, false) gradient", async () => {
    await rb("sum", -2.75, -1, false, 0.5);
});
test("sum(-2.75, -1, true)", async () => {
    await r("sum", -2.75, -1, true, -2.75);
});
test("sum(-2.75, -1, true) gradient", async () => {
    await rb("sum", -2.75, -1, true, 0.5);
});
test("sum([-2.75,0.75,-1.25,2.25,0.25], null, false)", async () => {
    await r("sum", [-2.75,0.75,-1.25,2.25,0.25], null, false, -0.75);
});
test("sum([-2.75,0.75,-1.25,2.25,0.25], null, false) gradient", async () => {
    await rb("sum", [-2.75,0.75,-1.25,2.25,0.25], null, false, [0.5,0.5,0.5,0.5,0.5]);
});
test("sum([-2.75,0.75,-1.25,2.25,0.25], null, true)", async () => {
    await r("sum", [-2.75,0.75,-1.25,2.25,0.25], null, true, [-0.75]);
});
test("sum([-2.75,0.75,-1.25,2.25,0.25], null, true) gradient", async () => {
    await rb("sum", [-2.75,0.75,-1.25,2.25,0.25], null, true, [0.5,0.5,0.5,0.5,0.5]);
});
test("sum([-2.75,0.75,-1.25,2.25,0.25], 0, false)", async () => {
    await r("sum", [-2.75,0.75,-1.25,2.25,0.25], 0, false, -0.75);
});
test("sum([-2.75,0.75,-1.25,2.25,0.25], 0, false) gradient", async () => {
    await rb("sum", [-2.75,0.75,-1.25,2.25,0.25], 0, false, [0.5,0.5,0.5,0.5,0.5]);
});
test("sum([-2.75,0.75,-1.25,2.25,0.25], 0, true)", async () => {
    await r("sum", [-2.75,0.75,-1.25,2.25,0.25], 0, true, [-0.75]);
});
test("sum([-2.75,0.75,-1.25,2.25,0.25], 0, true) gradient", async () => {
    await rb("sum", [-2.75,0.75,-1.25,2.25,0.25], 0, true, [0.5,0.5,0.5,0.5,0.5]);
});
test("sum([-2.75,0.75,-1.25,2.25,0.25], -1, false)", async () => {
    await r("sum", [-2.75,0.75,-1.25,2.25,0.25], -1, false, -0.75);
});
test("sum([-2.75,0.75,-1.25,2.25,0.25], -1, false) gradient", async () => {
    await rb("sum", [-2.75,0.75,-1.25,2.25,0.25], -1, false, [0.5,0.5,0.5,0.5,0.5]);
});
test("sum([-2.75,0.75,-1.25,2.25,0.25], -1, true)", async () => {
    await r("sum", [-2.75,0.75,-1.25,2.25,0.25], -1, true, [-0.75]);
});
test("sum([-2.75,0.75,-1.25,2.25,0.25], -1, true) gradient", async () => {
    await rb("sum", [-2.75,0.75,-1.25,2.25,0.25], -1, true, [0.5,0.5,0.5,0.5,0.5]);
});
test("sum([-2.75,0.75,-1.25,2.25,0.25], [0], false)", async () => {
    await r("sum", [-2.75,0.75,-1.25,2.25,0.25], [0], false, -0.75);
});
test("sum([-2.75,0.75,-1.25,2.25,0.25], [0], false) gradient", async () => {
    await rb("sum", [-2.75,0.75,-1.25,2.25,0.25], [0], false, [0.5,0.5,0.5,0.5,0.5]);
});
test("sum([-2.75,0.75,-1.25,2.25,0.25], [0], true)", async () => {
    await r("sum", [-2.75,0.75,-1.25,2.25,0.25], [0], true, [-0.75]);
});
test("sum([-2.75,0.75,-1.25,2.25,0.25], [0], true) gradient", async () => {
    await rb("sum", [-2.75,0.75,-1.25,2.25,0.25], [0], true, [0.5,0.5,0.5,0.5,0.5]);
});
test("sum([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], null, false)", async () => {
    await r("sum", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], null, false, -5.5);
});
test("sum([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], null, false) gradient", async () => {
    await rb("sum", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], null, false, [[0.5,0.5,0.5,0.5],[0.5,0.5,0.5,0.5],[0.5,0.5,0.5,0.5]]);
});
test("sum([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], null, true)", async () => {
    await r("sum", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], null, true, [[-5.5]]);
});
test("sum([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], null, true) gradient", async () => {
    await rb("sum", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], null, true, [[0.5,0.5,0.5,0.5],[0.5,0.5,0.5,0.5],[0.5,0.5,0.5,0.5]]);
});
test("sum([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], 0, false)", async () => {
    await r("sum", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], 0, false, [-4.75,0.25,-0.25,-0.75]);
});
test("sum([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], 0, false) gradient", async () => {
    await rb("sum", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], 0, false, [[0.5,0.75,1,1.25],[0.5,0.75,1,1.25],[0.5,0.75,1,1.25]]);
});
test("sum([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], 0, true)", async () => {
    await r("sum", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], 0, true, [[-4.75,0.25,-0.25,-0.75]]);
});
test("sum([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], 0, true) gradient", async () => {
    await rb("sum", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], 0, true, [[0.5,0.75,1,1.25],[0.5,0.75,1,1.25],[0.5,0.75,1,1.25]]);
});
test("sum([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], 1, false)", async () => {
    await r("sum", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], 1, false, [-1,0,-4.5]);
});
test("sum([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], 1, false) gradient", async () => {
    await rb("sum", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], 1, false, [[0.5,0.5,0.5,0.5],[0.75,0.75,0.75,0.75],[1,1,1,1]]);
});
test("sum([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], 1, true)", async () => {
    await r("sum", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], 1, true, [[-1],[0],[-4.5]]);
});
test("sum([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], 1, true) gradient", async () => {
    await rb("sum", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], 1, true, [[0.5,0.5,0.5,0.5],[0.75,0.75,0.75,0.75],[1,1,1,1]]);
});
test("sum([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], -1, false)", async () => {
    await r("sum", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], -1, false, [-1,0,-4.5]);
});
test("sum([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], -1, false) gradient", async () => {
    await rb("sum", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], -1, false, [[0.5,0.5,0.5,0.5],[0.75,0.75,0.75,0.75],[1,1,1,1]]);
});
test("sum([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], -1, true)", async () => {
    await r("sum", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], -1, true, [[-1],[0],[-4.5]]);
});
test("sum([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], -1, true) gradient", async () => {
    await rb("sum", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], -1, true, [[0.5,0.5,0.5,0.5],[0.75,0.75,0.75,0.75],[1,1,1,1]]);
});
test("sum([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [0,1], false)", async () => {
    await r("sum", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [0,1], false, -5.5);
});
test("sum([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [0,1], false) gradient", async () => {
    await rb("sum", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [0,1], false, [[0.5,0.5,0.5,0.5],[0.5,0.5,0.5,0.5],[0.5,0.5,0.5,0.5]]);
});
test("sum([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [0,1], true)", async () => {
    await r("sum", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [0,1], true, [[-5.5]]);
});
test("sum([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [0,1], true) gradient", async () => {
    await rb("sum", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [0,1], true, [[0.5,0.5,0.5,0.5],[0.5,0.5,0.5,0.5],[0.5,0.5,0.5,0.5]]);
});
test("sum([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [1,0], false)", async () => {
    await r("sum", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [1,0], false, -5.5);
});
test("sum([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [1,0], false) gradient", async () => {
    await rb("sum", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [1,0], false, [[0.5,0.5,0.5,0.5],[0.5,0.5,0.5,0.5],[0.5,0.5,0.5,0.5]]);
});
test("sum([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [1,0], true)", async () => {
    await r("sum", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [1,0], true, [[-5.5]]);
});
test("sum([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [1,0], true) gradient", async () => {
    await rb("sum", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [1,0], true, [[0.5,0.5,0.5,0.5],[0.5,0.5,0.5,0.5],[0.5,0.5,0.5,0.5]]);
});
test("sum([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [], false)", async () => {
    await r("sum", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [], false, -5.5);
});
test("sum([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [], false) gradient", async () => {
    await rb("sum", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [], false, [[0.5,0.5,0.5,0.5],[0.5,0.5,0.5,0.5],[0.5,0.5,0.5,0.5]]);
});
test("sum([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [], true)", async () => {
    await r("sum", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [], true, [[-5.5]]);
});
test("sum([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [], true) gradient", async () => {
    await rb("sum", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [], true, [[0.5,0.5,0.5,0.5],[0.5,0.5,0.5,0.5],[0.5,0.5,0.5,0.5]]);
});
test("sum([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], null, false)", async () => {
    await r("sum", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], null, false, -7.5);
});
test("sum([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], null, false) gradient", async () => {
    await rb("sum", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], null, false, [[[0.5,0.5,0.5,0.5],[0.5,0.5,0.5,0.5],[0.5,0.5,0.5,0.5]],[[0.5,0.5,0.5,0.5],[0.5,0.5,0.5,0.5],[0.5,0.5,0.5,0.5]]]);
});
test("sum([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], null, true)", async () => {
    await r("sum", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], null, true, [[[-7.5]]]);
});
test("sum([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], null, true) gradient", async () => {
    await rb("sum", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], null, true, [[[0.5,0.5,0.5,0.5],[0.5,0.5,0.5,0.5],[0.5,0.5,0.5,0.5]],[[0.5,0.5,0.5,0.5],[0.5,0.5,0.5,0.5],[0.5,0.5,0.5,0.5]]]);
});
test("sum([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 0, false)", async () => {
    await r("sum", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 0, false, [[-2,-0.5,1,2.5],[-1.5,0,1.5,-2.5],[-1,0.5,-3.5,-2]]);
});
test("sum([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 0, false) gradient", async () => {
    await rb("sum", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 0, false, [[[0.5,0.75,1,1.25],[0.5,0.75,1,1.25],[0.5,0.75,1,1.25]],[[0.5,0.75,1,1.25],[0.5,0.75,1,1.25],[0.5,0.75,1,1.25]]]);
});
test("sum([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 0, true)", async () => {
    await r("sum", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 0, true, [[[-2,-0.5,1,2.5],[-1.5,0,1.5,-2.5],[-1,0.5,-3.5,-2]]]);
});
test("sum([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 0, true) gradient", async () => {
    await rb("sum", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 0, true, [[[0.5,0.75,1,1.25],[0.5,0.75,1,1.25],[0.5,0.75,1,1.25]],[[0.5,0.75,1,1.25],[0.5,0.75,1,1.25],[0.5,0.75,1,1.25]]]);
});
test("sum([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 1, false)", async () => {
    await r("sum", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 1, false, [[-4.75,0.25,-0.25,-0.75],[0.25,-0.25,-0.75,-1.25]]);
});
test("sum([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 1, false) gradient", async () => {
    await rb("sum", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 1, false, [[[0.5,0.75,1,1.25],[0.5,0.75,1,1.25],[0.5,0.75,1,1.25]],[[0.5,0.75,1,1.25],[0.5,0.75,1,1.25],[0.5,0.75,1,1.25]]]);
});
test("sum([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 1, true)", async () => {
    await r("sum", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 1, true, [[[-4.75,0.25,-0.25,-0.75]],[[0.25,-0.25,-0.75,-1.25]]]);
});
test("sum([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 1, true) gradient", async () => {
    await rb("sum", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 1, true, [[[0.5,0.75,1,1.25],[0.5,0.75,1,1.25],[0.5,0.75,1,1.25]],[[0.5,0.75,1,1.25],[0.5,0.75,1,1.25],[0.5,0.75,1,1.25]]]);
});
test("sum([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 2, false)", async () => {
    await r("sum", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 2, false, [[-1,0,-4.5],[2,-2.5,-1.5]]);
});
test("sum([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 2, false) gradient", async () => {
    await rb("sum", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 2, false, [[[0.5,0.5,0.5,0.5],[0.75,0.75,0.75,0.75],[1,1,1,1]],[[1.25,1.25,1.25,1.25],[0.5,0.5,0.5,0.5],[0.75,0.75,0.75,0.75]]]);
});
test("sum([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 2, true)", async () => {
    await r("sum", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 2, true, [[[-1],[0],[-4.5]],[[2],[-2.5],[-1.5]]]);
});
test("sum([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 2, true) gradient", async () => {
    await rb("sum", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 2, true, [[[0.5,0.5,0.5,0.5],[0.75,0.75,0.75,0.75],[1,1,1,1]],[[1.25,1.25,1.25,1.25],[0.5,0.5,0.5,0.5],[0.75,0.75,0.75,0.75]]]);
});
test("sum([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [0,2], false)", async () => {
    await r("sum", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [0,2], false, [1,-2.5,-6]);
});
test("sum([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [0,2], false) gradient", async () => {
    await rb("sum", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [0,2], false, [[[0.5,0.5,0.5,0.5],[0.75,0.75,0.75,0.75],[1,1,1,1]],[[0.5,0.5,0.5,0.5],[0.75,0.75,0.75,0.75],[1,1,1,1]]]);
});
test("sum([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [0,2], true)", async () => {
    await r("sum", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [0,2], true, [[[1],[-2.5],[-6]]]);
});
test("sum([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [0,2], true) gradient", async () => {
    await rb("sum", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [0,2], true, [[[0.5,0.5,0.5,0.5],[0.75,0.75,0.75,0.75],[1,1,1,1]],[[0.5,0.5,0.5,0.5],[0.75,0.75,0.75,0.75],[1,1,1,1]]]);
});
test("sum([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [-1,-3], false)", async () => {
    await r("sum", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [-1,-3], false, [1,-2.5,-6]);
});
test("sum([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [-1,-3], false) gradient", async () => {
    await rb("sum", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [-1,-3], false, [[[0.5,0.5,0.5,0.5],[0.75,0.75,0.75,0.75],[1,1,1,1]],[[0.5,0.5,0.5,0.5],[0.75,0.75,0.75,0.75],[1,1,1,1]]]);
});
test("sum([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [-1,-3], true)", async () => {
    await r("sum", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [-1,-3], true, [[[1],[-2.5],[-6]]]);
});
test("sum([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [-1,-3], true) gradient", async () => {
    await rb("sum", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [-1,-3], true, [[[0.5,0.5,0.5,0.5],[0.75,0.75,0.75,0.75],[1,1,1,1]],[[0.5,0.5,0.5,0.5],[0.75,0.75,0.75,0.75],[1,1,1,1]]]);
});
test("sum([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [1,2], false)", async () => {
    await r("sum", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [1,2], false, [-5.5,-2]);
});
test("sum([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [1,2], false) gradient", async () => {
    await rb("sum", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [1,2], false, [[[0.5,0.5,0.5,0.5],[0.5,0.5,0.5,0.5],[0.5,0.5,0.5,0.5]],[[0.75,0.75,0.75,0.75],[0.75,0.75,0.75,0.75],[0.75,0.75,0.75,0.75]]]);
});
test("sum([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [1,2], true)", async () => {
    await r("sum", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [1,2], true, [[[-5.5]],[[-2]]]);
});
test("sum([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [1,2], true) gradient", async () => {
    await rb("sum", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [1,2], true, [[[0.5,0.5,0.5,0.5],[0.5,0.5,0.5,0.5],[0.5,0.5,0.5,0.5]],[[0.75,0.75,0.75,0.75],[0.75,0.75,0.75,0.75],[0.75,0.75,0.75,0.75]]]);
});
test("sum([[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], null, false)", async () => {
    await r("sum", [[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], null, false, -5.5);
});
test("sum([[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], null, false) gradient", async () => {
    await rb("sum", [[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], null, false, [[[[0.5,0.5],[0.5,0.5],[0.5,0.5]]],[[[0.5,0.5],[0.5,0.5],[0.5,0.5]]]]);
});
test("sum([[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], null, true)", async () => {
    await r("sum", [[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], null, true, [[[[-5.5]]]]);
});
test("sum([[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], null, true) gradient", async () => {
    await rb("sum", [[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], null, true, [[[[0.5,0.5],[0.5,0.5],[0.5,0.5]]],[[[0.5,0.5],[0.5,0.5],[0.5,0.5]]]]);
});
test("sum([[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], 1, false)", async () => {
    await r("sum", [[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], 1, false, [[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]],[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]);
});
test("sum([[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], 1, false) gradient", async () => {
    await rb("sum", [[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], 1, false, [[[[0.5,0.75],[1,1.25],[0.5,0.75]]],[[[1,1.25],[0.5,0.75],[1,1.25]]]]);
});
test("sum([[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], 1, true)", async () => {
    await r("sum", [[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], 1, true, [[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]]);
});
test("sum([[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], 1, true) gradient", async () => {
    await rb("sum", [[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], 1, true, [[[[0.5,0.75],[1,1.25],[0.5,0.75]]],[[[1,1.25],[0.5,0.75],[1,1.25]]]]);
});
test("sum([[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], [0,3], false)", async () => {
    await r("sum", [[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], [0,3], false, [[-0.5,0,-5]]);
});
test("sum([[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], [0,3], false) gradient", async () => {
    await rb("sum", [[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], [0,3], false, [[[[0.5,0.5],[0.75,0.75],[1,1]]],[[[0.5,0.5],[0.75,0.75],[1,1]]]]);
});
test("sum([[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], [0,3], true)", async () => {
    await r("sum", [[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], [0,3], true, [[[[-0.5],[0],[-5]]]]);
});
test("sum([[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], [0,3], true) gradient", async () => {
    await rb("sum", [[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], [0,3], true, [[[[0.5,0.5],[0.75,0.75],[1,1]]],[[[0.5,0.5],[0.75,0.75],[1,1]]]]);
});
test("sum([[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], [1,2], false)", async () => {
    await r("sum", [[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], [1,2], false, [[-3.75,1.25],[-1.25,-1.75]]);
});
test("sum([[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], [1,2], false) gradient", async () => {
    await rb("sum", [[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], [1,2], false, [[[[0.5,0.75],[0.5,0.75],[0.5,0.75]]],[[[1,1.25],[1,1.25],[1,1.25]]]]);
});
test("sum([[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], [1,2], true)", async () => {
    await r("sum", [[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], [1,2], true, [[[[-3.75,1.25]]],[[[-1.25,-1.75]]]]);
});
test("sum([[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], [1,2], true) gradient", async () => {
    await rb("sum", [[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], [1,2], true, [[[[0.5,0.75],[0.5,0.75],[0.5,0.75]]],[[[1,1.25],[1,1.25],[1,1.25]]]]);
});
test("sum([[0,1.5,0],[-2,0,0.5]], null, false)", async () => {
    await r("sum", [[0,1.5,0],[-2,0,0.5]], null, false, 0);
});
test("sum([[0,1.5,0],[-2,0,0.5]], null, false) gradient", async () => {
    await rb("sum", [[0,1.5,0],[-2,0,0.5]], null, false, [[0.5,0.5,0.5],[0.5,0.5,0.5]]);
});
test("sum([[0,1.5,0],[-2,0,0.5]], 1, false)", async () => {
    await r("sum", [[0,1.5,0],[-2,0,0.5]], 1, false, [1.5,-1.5]);
});
test("sum([[0,1.5,0],[-2,0,0.5]], 1, false) gradient", async () => {
    await rb("sum", [[0,1.5,0],[-2,0,0.5]], 1, false, [[0.5,0.5,0.5],[0.75,0.75,0.75]]);
});
test("countNonzero(-2.75, null, false)", async () => {
    await r("countNonzero", -2.75, null, false, 1);
});
test("countNonzero(-2.75, null, true)", async () => {
    await r("countNonzero", -2.75, null, true, 1);
});
test("countNonzero(-2.75, 0, false)", async () => {
    await r("countNonzero", -2.75, 0, false, 1);
});
test("countNonzero(-2.75, 0, true)", async () => {
    await r("countNonzero", -2.75, 0, true, 1);
});
test("countNonzero(-2.75, -1, false)", async () => {
    await r("countNonzero", -2.75, -1, false, 1);
});
test("countNonzero(-2.75, -1, true)", async () => {
    await r("countNonzero", -2.75, -1, true, 1);
});
test("countNonzero([-2.75,0.75,-1.25,2.25,0.25], null, false)", async () => {
    await r("countNonzero", [-2.75,0.75,-1.25,2.25,0.25], null, false, 5);
});
test("countNonzero([-2.75,0.75,-1.25,2.25,0.25], null, true)", async () => {
    await r("countNonzero", [-2.75,0.75,-1.25,2.25,0.25], null, true, [5]);
});
test("countNonzero([-2.75,0.75,-1.25,2.25,0.25], 0, false)", async () => {
    await r("countNonzero", [-2.75,0.75,-1.25,2.25,0.25], 0, false, 5);
});
test("countNonzero([-2.75,0.75,-1.25,2.25,0.25], 0, true)", async () => {
    await r("countNonzero", [-2.75,0.75,-1.25,2.25,0.25], 0, true, [5]);
});
test("countNonzero([-2.75,0.75,-1.25,2.25,0.25], -1, false)", async () => {
    await r("countNonzero", [-2.75,0.75,-1.25,2.25,0.25], -1, false, 5);
});
test("countNonzero([-2.75,0.75,-1.25,2.25,0.25], -1, true)", async () => {
    await r("countNonzero", [-2.75,0.75,-1.25,2.25,0.25], -1, true, [5]);
});
test("countNonzero([-2.75,0.75,-1.25,2.25,0.25], [0], false)", async () => {
    await r("countNonzero", [-2.75,0.75,-1.25,2.25,0.25], [0], false, 5);
});
test("countNonzero([-2.75,0.75,-1.25,2.25,0.25], [0], true)", async () => {
    await r("countNonzero", [-2.75,0.75,-1.25,2.25,0.25], [0], true, [5]);
});
test("countNonzero([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], null, false)", async () => {
    await r("countNonzero", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], null, false, 12);
});
test("countNonzero([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], null, true)", async () => {
    await r("countNonzero", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], null, true, [[12]]);
});
test("countNonzero([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], 0, false)", async () => {
    await r("countNonzero", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], 0, false, [3,3,3,3]);
});
test("countNonzero([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], 0, true)", async () => {
    await r("countNonzero", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], 0, true, [[3,3,3,3]]);
});
test("countNonzero([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], 1, false)", async () => {
    await r("countNonzero", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], 1, false, [4,4,4]);
});
test("countNonzero([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], 1, true)", async () => {
    await r("countNonzero", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], 1, true, [[4],[4],[4]]);
});
test("countNonzero([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], -1, false)", async () => {
    await r("countNonzero", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], -1, false, [4,4,4]);
});
test("countNonzero([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], -1, true)", async () => {
    await r("countNonzero", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], -1, true, [[4],[4],[4]]);
});
test("countNonzero([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [0,1], false)", async () => {
    await r("countNonzero", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [0,1], false, 12);
});
test("countNonzero([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [0,1], true)", async () => {
    await r("countNonzero", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [0,1], true, [[12]]);
});
test("countNonzero([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [1,0], false)", async () => {
    await r("countNonzero", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [1,0], false, 12);
});
test("countNonzero([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [1,0], true)", async () => {
    await r("countNonzero", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [1,0], true, [[12]]);
});
test("countNonzero([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [], false)", async () => {
    await r("countNonzero", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [], false, 12);
});
test("countNonzero([[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [], true)", async () => {
    await r("countNonzero", [[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]], [], true, [[12]]);
});
test("countNonzero([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], null, false)", async () => {
    await r("countNonzero", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], null, false, 24);
});
test("countNonzero([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], null, true)", async () => {
    await r("countNonzero", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], null, true, [[[24]]]);
});
test("countNonzero([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 0, false)", async () => {
    await r("countNonzero", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 0, false, [[2,2,2,2],[2,2,2,2],[2,2,2,2]]);
});
test("countNonzero([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 0, true)", async () => {
    await r("countNonzero", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 0, true, [[[2,2,2,2],[2,2,2,2],[2,2,2,2]]]);
});
test("countNonzero([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 1, false)", async () => {
    await r("countNonzero", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 1, false, [[3,3,3,3],[3,3,3,3]]);
});
test("countNonzero([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 1, true)", async () => {
    await r("countNonzero", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 1, true, [[[3,3,3,3]],[[3,3,3,3]]]);
});
test("countNonzero([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 2, false)", async () => {
    await r("countNonzero", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 2, false, [[4,4,4],[4,4,4]]);
});
test("countNonzero([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 2, true)", async () => {
    await r("countNonzero", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], 2, true, [[[4],[4],[4]],[[4],[4],[4]]]);
});
test("countNonzero([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [0,2], false)", async () => {
    await r("countNonzero", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [0,2], false, [8,8,8]);
});
test("countNonzero([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [0,2], true)", async () => {
    await r("countNonzero", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [0,2], true, [[[8],[8],[8]]]);
});
test("countNonzero([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [-1,-3], false)", async () => {
    await r("countNonzero", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [-1,-3], false, [8,8,8]);
});
test("countNonzero([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [-1,-3], true)", async () => {
    await r("countNonzero", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [-1,-3], true, [[[8],[8],[8]]]);
});
test("countNonzero([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [1,2], false)", async () => {
    await r("countNonzero", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [1,2], false, [12,12]);
});
test("countNonzero([[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [1,2], true)", async () => {
    await r("countNonzero", [[[-2.75,0.75,-1.25,2.25],[0.25,-1.75,1.75,-0.25],[-2.25,1.25,-0.75,-2.75]],[[0.75,-1.25,2.25,0.25],[-1.75,1.75,-0.25,-2.25],[1.25,-0.75,-2.75,0.75]]], [1,2], true, [[[12]],[[12]]]);
});
test("countNonzero([[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], null, false)", async () => {
    await r("countNonzero", [[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], null, false, 12);
});
test("countNonzero([[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], null, true)", async () => {
    await r("countNonzero", [[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], null, true, [[[[12]]]]);
});
test("countNonzero([[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], 1, false)", async () => {
    await r("countNonzero", [[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], 1, false, [[[1,1],[1,1],[1,1]],[[1,1],[1,1],[1,1]]]);
});
test("countNonzero([[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], 1, true)", async () => {
    await r("countNonzero", [[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], 1, true, [[[[1,1],[1,1],[1,1]]],[[[1,1],[1,1],[1,1]]]]);
});
test("countNonzero([[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], [0,3], false)", async () => {
    await r("countNonzero", [[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], [0,3], false, [[4,4,4]]);
});
test("countNonzero([[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], [0,3], true)", async () => {
    await r("countNonzero", [[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], [0,3], true, [[[[4],[4],[4]]]]);
});
test("countNonzero([[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], [1,2], false)", async () => {
    await r("countNonzero", [[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], [1,2], false, [[3,3],[3,3]]);
});
test("countNonzero([[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], [1,2], true)", async () => {
    await r("countNonzero", [[[[-2.75,0.75],[-1.25,2.25],[0.25,-1.75]]],[[[1.75,-0.25],[-2.25,1.25],[-0.75,-2.75]]]], [1,2], true, [[[[3,3]]],[[[3,3]]]]);
});
test("countNonzero([[0,1.5,0],[-2,0,0.5]], null, false)", async () => {
    await r("countNonzero", [[0,1.5,0],[-2,0,0.5]], null, false, 3);
});
test("countNonzero([[0,1.5,0],[-2,0,0.5]], 1, false)", async () => {
    await r("countNonzero", [[0,1.5,0],[-2,0,0.5]], 1, false, [1,2]);
});
test("erf([-2])", async () => {
    await f("erf", [[-2]], [[-0.9953222870826721]]);
});
test("erf([-2]) gradient", async () => {
    await b("erf", [[-2]], [[0.02066698670387268]], false);
});
test("erf([-1])", async () => {
    await f("erf", [[-1]], [[-0.8427007794380188]]);
});
test("erf([-1]) gradient", async () => {
    await b("erf", [[-1]], [[0.41510751843452454]], false);
});
test("erf([-0.5])", async () => {
    await f("erf", [[-0.5]], [[-0.5204998850822449]]);
});
test("erf([-0.5]) gradient", async () => {
    await b("erf", [[-0.5]], [[0.8787826299667358]], false);
});
test("erf([0])", async () => {
    await f("erf", [[0]], [[0]]);
});
test("erf([0]) gradient", async () => {
    await b("erf", [[0]], [[1.128379225730896]], false);
});
test("erf([0.5])", async () => {
    await f("erf", [[0.5]], [[0.5204998850822449]]);
});
test("erf([0.5]) gradient", async () => {
    await b("erf", [[0.5]], [[0.8787826299667358]], false);
});
test("erf([1])", async () => {
    await f("erf", [[1]], [[0.8427007794380188]]);
});
test("erf([1]) gradient", async () => {
    await b("erf", [[1]], [[0.41510751843452454]], false);
});
test("erf([2])", async () => {
    await f("erf", [[2]], [[0.9953222870826721]]);
});
test("erf([2]) gradient", async () => {
    await b("erf", [[2]], [[0.02066698670387268]], false);
});
test("erf_([-2])", async () => {
    await f("erf_", [[-2]], [[-0.9953222870826721]]);
});
test("erf_([-1])", async () => {
    await f("erf_", [[-1]], [[-0.8427007794380188]]);
});
test("erf_([-0.5])", async () => {
    await f("erf_", [[-0.5]], [[-0.5204998850822449]]);
});
test("erf_([0])", async () => {
    await f("erf_", [[0]], [[0]]);
});
test("erf_([0.5])", async () => {
    await f("erf_", [[0.5]], [[0.5204998850822449]]);
});
test("erf_([1])", async () => {
    await f("erf_", [[1]], [[0.8427007794380188]]);
});
test("erf_([2])", async () => {
    await f("erf_", [[2]], [[0.9953222870826721]]);
});
test("gelu([-2])", async () => {
    await f("gelu", [[-2]], [[-0.04550027847290039]]);
});
test("gelu([-2]) gradient", async () => {
    await b("gelu", [[-2]], [[-0.08523179590702057]], false);
});
test("gelu([-1])", async () => {
    await f("gelu", [[-1]], [[-0.15865525603294373]]);
});
test("gelu([-1]) gradient", async () => {
    await b("gelu", [[-1]], [[-0.08331547677516937]], false);
});
test("gelu([-0.5])", async () => {
    await f("gelu", [[-0.5]], [[-0.1542687714099884]]);
});
test("gelu([-0.5]) gradient", async () => {
    await b("gelu", [[-0.5]], [[0.1325048804283142]], false);
});
test("gelu([0])", async () => {
    await f("gelu", [[0]], [[0]]);
});
test("gelu([0]) gradient", async () => {
    await b("gelu", [[0]], [[0.5]], false);
});
test("gelu([0.5])", async () => {
    await f("gelu", [[0.5]], [[0.3457312285900116]]);
});
test("gelu([0.5]) gradient", async () => {
    await b("gelu", [[0.5]], [[0.8674951195716858]], false);
});
test("gelu([1])", async () => {
    await f("gelu", [[1]], [[0.8413447141647339]]);
});
test("gelu([1]) gradient", async () => {
    await b("gelu", [[1]], [[1.0833154916763306]], false);
});
test("gelu([2])", async () => {
    await f("gelu", [[2]], [[1.9544997215270996]]);
});
test("gelu([2]) gradient", async () => {
    await b("gelu", [[2]], [[1.0852317810058594]], false);
});
test("gelu([-4])", async () => {
    await f("gelu", [[-4]], [[-0.00012671947479248047]]);
});
test("gelu([-4]) gradient", async () => {
    await b("gelu", [[-4]], [[-0.0005036410293541849]], false);
});
test("gelu([4])", async () => {
    await f("gelu", [[4]], [[3.999873161315918]]);
});
test("gelu([4]) gradient", async () => {
    await b("gelu", [[4]], [[1.000503659248352]], false);
});
test("gelu_([-2])", async () => {
    await f("gelu_", [[-2]], [[-0.04550027847290039]]);
});
test("gelu_([-1])", async () => {
    await f("gelu_", [[-1]], [[-0.15865525603294373]]);
});
test("gelu_([-0.5])", async () => {
    await f("gelu_", [[-0.5]], [[-0.1542687714099884]]);
});
test("gelu_([0])", async () => {
    await f("gelu_", [[0]], [[0]]);
});
test("gelu_([0.5])", async () => {
    await f("gelu_", [[0.5]], [[0.3457312285900116]]);
});
test("gelu_([1])", async () => {
    await f("gelu_", [[1]], [[0.8413447141647339]]);
});
test("gelu_([2])", async () => {
    await f("gelu_", [[2]], [[1.9544997215270996]]);
});
test("gelu_([-4])", async () => {
    await f("gelu_", [[-4]], [[-0.00012671947479248047]]);
});
test("gelu_([4])", async () => {
    await f("gelu_", [[4]], [[3.999873161315918]]);
});
test("geluTanh([-2])", async () => {
    await f("geluTanh", [[-2]], [[-0.04540228843688965]]);
});
test("geluTanh([-2]) gradient", async () => {
    await b("geluTanh", [[-2]], [[-0.08609922230243683]], false);
});
test("geluTanh([-1])", async () => {
    await f("geluTanh", [[-1]], [[-0.15880799293518066]]);
});
test("geluTanh([-1]) gradient", async () => {
    await b("geluTanh", [[-1]], [[-0.08296409249305725]], false);
});
test("geluTanh([-0.5])", async () => {
    await f("geluTanh", [[-0.5]], [[-0.1542859971523285]]);
});
test("geluTanh([-0.5]) gradient", async () => {
    await b("geluTanh", [[-0.5]], [[0.1326301097869873]], false);
});
test("geluTanh([0])", async () => {
    await f("geluTanh", [[0]], [[0]]);
});
test("geluTanh([0]) gradient", async () => {
    await b("geluTanh", [[0]], [[0.5]], false);
});
test("geluTanh([0.5])", async () => {
    await f("geluTanh", [[0.5]], [[0.3457140028476715]]);
});
test("geluTanh([0.5]) gradient", async () => {
    await b("geluTanh", [[0.5]], [[0.8673698902130127]], false);
});
test("geluTanh([1])", async () => {
    await f("geluTanh", [[1]], [[0.8411920070648193]]);
});
test("geluTanh([1]) gradient", async () => {
    await b("geluTanh", [[1]], [[1.0829640626907349]], false);
});
test("geluTanh([2])", async () => {
    await f("geluTanh", [[2]], [[1.9545977115631104]]);
});
test("geluTanh([2]) gradient", async () => {
    await b("geluTanh", [[2]], [[1.0860992670059204]], false);
});
test("geluTanh_([-2])", async () => {
    await f("geluTanh_", [[-2]], [[-0.04540228843688965]]);
});
test("geluTanh_([-1])", async () => {
    await f("geluTanh_", [[-1]], [[-0.15880799293518066]]);
});
test("geluTanh_([-0.5])", async () => {
    await f("geluTanh_", [[-0.5]], [[-0.1542859971523285]]);
});
test("geluTanh_([0])", async () => {
    await f("geluTanh_", [[0]], [[0]]);
});
test("geluTanh_([0.5])", async () => {
    await f("geluTanh_", [[0.5]], [[0.3457140028476715]]);
});
test("geluTanh_([1])", async () => {
    await f("geluTanh_", [[1]], [[0.8411920070648193]]);
});
test("geluTanh_([2])", async () => {
    await f("geluTanh_", [[2]], [[1.9545977115631104]]);
});
test("hardsigmoid([-2])", async () => {
    await f("hardsigmoid", [[-2]], [[0.1666666716337204]]);
});
test("hardsigmoid([-2]) gradient", async () => {
    await b("hardsigmoid", [[-2]], [[0.1666666716337204]], false);
});
test("hardsigmoid([-1])", async () => {
    await f("hardsigmoid", [[-1]], [[0.3333333432674408]]);
});
test("hardsigmoid([-1]) gradient", async () => {
    await b("hardsigmoid", [[-1]], [[0.1666666716337204]], false);
});
test("hardsigmoid([-0.5])", async () => {
    await f("hardsigmoid", [[-0.5]], [[0.4166666567325592]]);
});
test("hardsigmoid([-0.5]) gradient", async () => {
    await b("hardsigmoid", [[-0.5]], [[0.1666666716337204]], false);
});
test("hardsigmoid([0])", async () => {
    await f("hardsigmoid", [[0]], [[0.5]]);
});
test("hardsigmoid([0]) gradient", async () => {
    await b("hardsigmoid", [[0]], [[0.1666666716337204]], false);
});
test("hardsigmoid([0.5])", async () => {
    await f("hardsigmoid", [[0.5]], [[0.5833333134651184]]);
});
test("hardsigmoid([0.5]) gradient", async () => {
    await b("hardsigmoid", [[0.5]], [[0.1666666716337204]], false);
});
test("hardsigmoid([1])", async () => {
    await f("hardsigmoid", [[1]], [[0.6666666865348816]]);
});
test("hardsigmoid([1]) gradient", async () => {
    await b("hardsigmoid", [[1]], [[0.1666666716337204]], false);
});
test("hardsigmoid([2])", async () => {
    await f("hardsigmoid", [[2]], [[0.8333333134651184]]);
});
test("hardsigmoid([2]) gradient", async () => {
    await b("hardsigmoid", [[2]], [[0.1666666716337204]], false);
});
test("hardsigmoid([-4])", async () => {
    await f("hardsigmoid", [[-4]], [[0]]);
});
test("hardsigmoid([-4]) gradient", async () => {
    await b("hardsigmoid", [[-4]], [[0]], false);
});
test("hardsigmoid([-3])", async () => {
    await f("hardsigmoid", [[-3]], [[0]]);
});
test("hardsigmoid([-3]) gradient", async () => {
    await b("hardsigmoid", [[-3]], [[0]], false);
});
test("hardsigmoid([3])", async () => {
    await f("hardsigmoid", [[3]], [[1]]);
});
test("hardsigmoid([3]) gradient", async () => {
    await b("hardsigmoid", [[3]], [[0]], false);
});
test("hardsigmoid([4])", async () => {
    await f("hardsigmoid", [[4]], [[1]]);
});
test("hardsigmoid([4]) gradient", async () => {
    await b("hardsigmoid", [[4]], [[0]], false);
});
test("hardsigmoid_([-2])", async () => {
    await f("hardsigmoid_", [[-2]], [[0.1666666716337204]]);
});
test("hardsigmoid_([-1])", async () => {
    await f("hardsigmoid_", [[-1]], [[0.3333333432674408]]);
});
test("hardsigmoid_([-0.5])", async () => {
    await f("hardsigmoid_", [[-0.5]], [[0.4166666567325592]]);
});
test("hardsigmoid_([0])", async () => {
    await f("hardsigmoid_", [[0]], [[0.5]]);
});
test("hardsigmoid_([0.5])", async () => {
    await f("hardsigmoid_", [[0.5]], [[0.5833333134651184]]);
});
test("hardsigmoid_([1])", async () => {
    await f("hardsigmoid_", [[1]], [[0.6666666865348816]]);
});
test("hardsigmoid_([2])", async () => {
    await f("hardsigmoid_", [[2]], [[0.8333333134651184]]);
});
test("hardsigmoid_([-4])", async () => {
    await f("hardsigmoid_", [[-4]], [[0]]);
});
test("hardsigmoid_([-3])", async () => {
    await f("hardsigmoid_", [[-3]], [[0]]);
});
test("hardsigmoid_([3])", async () => {
    await f("hardsigmoid_", [[3]], [[1]]);
});
test("hardsigmoid_([4])", async () => {
    await f("hardsigmoid_", [[4]], [[1]]);
});
test("hardswish([-2])", async () => {
    await f("hardswish", [[-2]], [[-0.3333333432674408]]);
});
test("hardswish([-2]) gradient", async () => {
    await b("hardswish", [[-2]], [[-0.1666666865348816]], false);
});
test("hardswish([-1])", async () => {
    await f("hardswish", [[-1]], [[-0.3333333432674408]]);
});
test("hardswish([-1]) gradient", async () => {
    await b("hardswish", [[-1]], [[0.1666666567325592]], false);
});
test("hardswish([-0.5])", async () => {
    await f("hardswish", [[-0.5]], [[-0.2083333283662796]]);
});
test("hardswish([-0.5]) gradient", async () => {
    await b("hardswish", [[-0.5]], [[0.3333333134651184]], false);
});
test("hardswish([0])", async () => {
    await f("hardswish", [[0]], [[0]]);
});
test("hardswish([0]) gradient", async () => {
    await b("hardswish", [[0]], [[0.5]], false);
});
test("hardswish([0.5])", async () => {
    await f("hardswish", [[0.5]], [[0.2916666567325592]]);
});
test("hardswish([0.5]) gradient", async () => {
    await b("hardswish", [[0.5]], [[0.6666666865348816]], false);
});
test("hardswish([1])", async () => {
    await f("hardswish", [[1]], [[0.6666666865348816]]);
});
test("hardswish([1]) gradient", async () => {
    await b("hardswish", [[1]], [[0.8333333730697632]], false);
});
test("hardswish([2])", async () => {
    await f("hardswish", [[2]], [[1.6666666269302368]]);
});
test("hardswish([2]) gradient", async () => {
    await b("hardswish", [[2]], [[1.1666667461395264]], false);
});
test("hardswish([-4])", async () => {
    await f("hardswish", [[-4]], [[0]]);
});
test("hardswish([-4]) gradient", async () => {
    await b("hardswish", [[-4]], [[0]], false);
});
test("hardswish([-3])", async () => {
    await f("hardswish", [[-3]], [[0]]);
});
test("hardswish([-3]) gradient", async () => {
    await b("hardswish", [[-3]], [[0]], false);
});
test("hardswish([3])", async () => {
    await f("hardswish", [[3]], [[3]]);
});
test("hardswish([3]) gradient", async () => {
    await b("hardswish", [[3]], [[1]], false);
});
test("hardswish([4])", async () => {
    await f("hardswish", [[4]], [[4]]);
});
test("hardswish([4]) gradient", async () => {
    await b("hardswish", [[4]], [[1]], false);
});
test("hardswish_([-2])", async () => {
    await f("hardswish_", [[-2]], [[-0.3333333432674408]]);
});
test("hardswish_([-1])", async () => {
    await f("hardswish_", [[-1]], [[-0.3333333432674408]]);
});
test("hardswish_([-0.5])", async () => {
    await f("hardswish_", [[-0.5]], [[-0.2083333283662796]]);
});
test("hardswish_([0])", async () => {
    await f("hardswish_", [[0]], [[0]]);
});
test("hardswish_([0.5])", async () => {
    await f("hardswish_", [[0.5]], [[0.2916666567325592]]);
});
test("hardswish_([1])", async () => {
    await f("hardswish_", [[1]], [[0.6666666865348816]]);
});
test("hardswish_([2])", async () => {
    await f("hardswish_", [[2]], [[1.6666666269302368]]);
});
test("hardswish_([-4])", async () => {
    await f("hardswish_", [[-4]], [[0]]);
});
test("hardswish_([-3])", async () => {
    await f("hardswish_", [[-3]], [[0]]);
});
test("hardswish_([3])", async () => {
    await f("hardswish_", [[3]], [[3]]);
});
test("hardswish_([4])", async () => {
    await f("hardswish_", [[4]], [[4]]);
});
test("logsigmoid([-2])", async () => {
    await f("logsigmoid", [[-2]], [[-2.1269280910491943]]);
});
test("logsigmoid([-2]) gradient", async () => {
    await b("logsigmoid", [[-2]], [[0.8807970881462097]], false);
});
test("logsigmoid([-1])", async () => {
    await f("logsigmoid", [[-1]], [[-1.3132617473602295]]);
});
test("logsigmoid([-1]) gradient", async () => {
    await b("logsigmoid", [[-1]], [[0.7310585975646973]], false);
});
test("logsigmoid([-0.5])", async () => {
    await f("logsigmoid", [[-0.5]], [[-0.9740769863128662]]);
});
test("logsigmoid([-0.5]) gradient", async () => {
    await b("logsigmoid", [[-0.5]], [[0.6224592924118042]], false);
});
test("logsigmoid([0])", async () => {
    await f("logsigmoid", [[0]], [[-0.6931471824645996]]);
});
test("logsigmoid([0]) gradient", async () => {
    await b("logsigmoid", [[0]], [[0.5]], false);
});
test("logsigmoid([0.5])", async () => {
    await f("logsigmoid", [[0.5]], [[-0.4740769863128662]]);
});
test("logsigmoid([0.5]) gradient", async () => {
    await b("logsigmoid", [[0.5]], [[0.3775406777858734]], false);
});
test("logsigmoid([1])", async () => {
    await f("logsigmoid", [[1]], [[-0.3132616877555847]]);
});
test("logsigmoid([1]) gradient", async () => {
    await b("logsigmoid", [[1]], [[0.2689414322376251]], false);
});
test("logsigmoid([2])", async () => {
    await f("logsigmoid", [[2]], [[-0.12692801654338837]]);
});
test("logsigmoid([2]) gradient", async () => {
    await b("logsigmoid", [[2]], [[0.11920291930437088]], false);
});
test("logsigmoid_([-2])", async () => {
    await f("logsigmoid_", [[-2]], [[-2.1269280910491943]]);
});
test("logsigmoid_([-1])", async () => {
    await f("logsigmoid_", [[-1]], [[-1.3132617473602295]]);
});
test("logsigmoid_([-0.5])", async () => {
    await f("logsigmoid_", [[-0.5]], [[-0.9740769863128662]]);
});
test("logsigmoid_([0])", async () => {
    await f("logsigmoid_", [[0]], [[-0.6931471824645996]]);
});
test("logsigmoid_([0.5])", async () => {
    await f("logsigmoid_", [[0.5]], [[-0.4740769863128662]]);
});
test("logsigmoid_([1])", async () => {
    await f("logsigmoid_", [[1]], [[-0.3132616877555847]]);
});
test("logsigmoid_([2])", async () => {
    await f("logsigmoid_", [[2]], [[-0.12692801654338837]]);
});
test("mish([-2])", async () => {
    await f("mish", [[-2]], [[-0.2525014579296112]]);
});
test("mish([-2]) gradient", async () => {
    await b("mish", [[-2]], [[-0.10835510492324829]], false);
});
test("mish([-1])", async () => {
    await f("mish", [[-1]], [[-0.3034014403820038]]);
});
test("mish([-1]) gradient", async () => {
    await b("mish", [[-1]], [[0.059216730296611786]], false);
});
test("mish([-0.5])", async () => {
    await f("mish", [[-0.5]], [[-0.22074376046657562]]);
});
test("mish([-0.5]) gradient", async () => {
    await b("mish", [[-0.5]], [[0.2895106375217438]], false);
});
test("mish([0])", async () => {
    await f("mish", [[0]], [[0]]);
});
test("mish([0]) gradient", async () => {
    await b("mish", [[0]], [[0.6000000238418579]], false);
});
test("mish([0.5])", async () => {
    await f("mish", [[0.5]], [[0.37524524331092834]]);
});
test("mish([0.5]) gradient", async () => {
    await b("mish", [[0.5]], [[0.8864244222640991]], false);
});
test("mish([1])", async () => {
    await f("mish", [[1]], [[0.8650983572006226]]);
});
test("mish([1]) gradient", async () => {
    await b("mish", [[1]], [[1.0490362644195557]], false);
});
test("mish([2])", async () => {
    await f("mish", [[2]], [[1.9439589977264404]]);
});
test("mish([2]) gradient", async () => {
    await b("mish", [[2]], [[1.0693179368972778]], false);
});
test("mish_([-2])", async () => {
    await f("mish_", [[-2]], [[-0.2525014579296112]]);
});
test("mish_([-1])", async () => {
    await f("mish_", [[-1]], [[-0.3034014403820038]]);
});
test("mish_([-0.5])", async () => {
    await f("mish_", [[-0.5]], [[-0.22074376046657562]]);
});
test("mish_([0])", async () => {
    await f("mish_", [[0]], [[0]]);
});
test("mish_([0.5])", async () => {
    await f("mish_", [[0.5]], [[0.37524524331092834]]);
});
test("mish_([1])", async () => {
    await f("mish_", [[1]], [[0.8650983572006226]]);
});
test("mish_([2])", async () => {
    await f("mish_", [[2]], [[1.9439589977264404]]);
});
test("quickGelu([-2])", async () => {
    await f("quickGelu", [[-2]], [[-0.06434137374162674]]);
});
test("quickGelu([-2]) gradient", async () => {
    await b("quickGelu", [[-2]], [[-0.07381534576416016]], false);
});
test("quickGelu([-1])", async () => {
    await f("quickGelu", [[-1]], [[-0.15420423448085785]]);
});
test("quickGelu([-1]) gradient", async () => {
    await b("quickGelu", [[-1]], [[-0.06777961552143097]], false);
});
test("quickGelu([-0.5])", async () => {
    await f("quickGelu", [[-0.5]], [[-0.14961156249046326]]);
});
test("quickGelu([-0.5]) gradient", async () => {
    await b("quickGelu", [[-0.5]], [[0.12077808380126953]], false);
});
test("quickGelu([0])", async () => {
    await f("quickGelu", [[0]], [[0]]);
});
test("quickGelu([0]) gradient", async () => {
    await b("quickGelu", [[0]], [[0.5]], false);
});
test("quickGelu([0.5])", async () => {
    await f("quickGelu", [[0.5]], [[0.35038843750953674]]);
});
test("quickGelu([0.5]) gradient", async () => {
    await b("quickGelu", [[0.5]], [[0.8792219161987305]], false);
});
test("quickGelu([1])", async () => {
    await f("quickGelu", [[1]], [[0.845795750617981]]);
});
test("quickGelu([1]) gradient", async () => {
    await b("quickGelu", [[1]], [[1.0677796602249146]], false);
});
test("quickGelu([2])", async () => {
    await f("quickGelu", [[2]], [[1.935658574104309]]);
});
test("quickGelu([2]) gradient", async () => {
    await b("quickGelu", [[2]], [[1.0738154649734497]], false);
});
test("quickGelu_([-2])", async () => {
    await f("quickGelu_", [[-2]], [[-0.06434137374162674]]);
});
test("quickGelu_([-1])", async () => {
    await f("quickGelu_", [[-1]], [[-0.15420423448085785]]);
});
test("quickGelu_([-0.5])", async () => {
    await f("quickGelu_", [[-0.5]], [[-0.14961156249046326]]);
});
test("quickGelu_([0])", async () => {
    await f("quickGelu_", [[0]], [[0]]);
});
test("quickGelu_([0.5])", async () => {
    await f("quickGelu_", [[0.5]], [[0.35038843750953674]]);
});
test("quickGelu_([1])", async () => {
    await f("quickGelu_", [[1]], [[0.845795750617981]]);
});
test("quickGelu_([2])", async () => {
    await f("quickGelu_", [[2]], [[1.935658574104309]]);
});
test("relu6([-2])", async () => {
    await f("relu6", [[-2]], [[0]]);
});
test("relu6([-2]) gradient", async () => {
    await b("relu6", [[-2]], [[0]], false);
});
test("relu6([-1])", async () => {
    await f("relu6", [[-1]], [[0]]);
});
test("relu6([-1]) gradient", async () => {
    await b("relu6", [[-1]], [[0]], false);
});
test("relu6([-0.5])", async () => {
    await f("relu6", [[-0.5]], [[0]]);
});
test("relu6([-0.5]) gradient", async () => {
    await b("relu6", [[-0.5]], [[0]], false);
});
test("relu6([0])", async () => {
    await f("relu6", [[0]], [[0]]);
});
test("relu6([0]) gradient", async () => {
    await b("relu6", [[0]], [[0]], false);
});
test("relu6([0.5])", async () => {
    await f("relu6", [[0.5]], [[0.5]]);
});
test("relu6([0.5]) gradient", async () => {
    await b("relu6", [[0.5]], [[1]], false);
});
test("relu6([1])", async () => {
    await f("relu6", [[1]], [[1]]);
});
test("relu6([1]) gradient", async () => {
    await b("relu6", [[1]], [[1]], false);
});
test("relu6([2])", async () => {
    await f("relu6", [[2]], [[2]]);
});
test("relu6([2]) gradient", async () => {
    await b("relu6", [[2]], [[1]], false);
});
test("relu6([3])", async () => {
    await f("relu6", [[3]], [[3]]);
});
test("relu6([3]) gradient", async () => {
    await b("relu6", [[3]], [[1]], false);
});
test("relu6([6])", async () => {
    await f("relu6", [[6]], [[6]]);
});
test("relu6([6]) gradient", async () => {
    await b("relu6", [[6]], [[0]], false);
});
test("relu6([7])", async () => {
    await f("relu6", [[7]], [[6]]);
});
test("relu6([7]) gradient", async () => {
    await b("relu6", [[7]], [[0]], false);
});
test("relu6_([-2])", async () => {
    await f("relu6_", [[-2]], [[0]]);
});
test("relu6_([-1])", async () => {
    await f("relu6_", [[-1]], [[0]]);
});
test("relu6_([-0.5])", async () => {
    await f("relu6_", [[-0.5]], [[0]]);
});
test("relu6_([0])", async () => {
    await f("relu6_", [[0]], [[0]]);
});
test("relu6_([0.5])", async () => {
    await f("relu6_", [[0.5]], [[0.5]]);
});
test("relu6_([1])", async () => {
    await f("relu6_", [[1]], [[1]]);
});
test("relu6_([2])", async () => {
    await f("relu6_", [[2]], [[2]]);
});
test("relu6_([3])", async () => {
    await f("relu6_", [[3]], [[3]]);
});
test("relu6_([6])", async () => {
    await f("relu6_", [[6]], [[6]]);
});
test("relu6_([7])", async () => {
    await f("relu6_", [[7]], [[6]]);
});
test("selu([-2])", async () => {
    await f("selu", [[-2]], [[-1.5201665163040161]]);
});
test("selu([-2]) gradient", async () => {
    await b("selu", [[-2]], [[0.23793286085128784]], false);
});
test("selu([-1])", async () => {
    await f("selu", [[-1]], [[-1.1113307476043701]]);
});
test("selu([-1]) gradient", async () => {
    await b("selu", [[-1]], [[0.6467686295509338]], false);
});
test("selu([-0.5])", async () => {
    await f("selu", [[-0.5]], [[-0.6917581558227539]]);
});
test("selu([-0.5]) gradient", async () => {
    await b("selu", [[-0.5]], [[1.0663411617279053]], false);
});
test("selu([0])", async () => {
    await f("selu", [[0]], [[0]]);
});
test("selu([0]) gradient", async () => {
    await b("selu", [[0]], [[1.7580993175506592]], false);
});
test("selu([0.5])", async () => {
    await f("selu", [[0.5]], [[0.5253505110740662]]);
});
test("selu([0.5]) gradient", async () => {
    await b("selu", [[0.5]], [[1.0507010221481323]], false);
});
test("selu([1])", async () => {
    await f("selu", [[1]], [[1.0507010221481323]]);
});
test("selu([1]) gradient", async () => {
    await b("selu", [[1]], [[1.0507010221481323]], false);
});
test("selu([2])", async () => {
    await f("selu", [[2]], [[2.1014020442962646]]);
});
test("selu([2]) gradient", async () => {
    await b("selu", [[2]], [[1.0507010221481323]], false);
});
test("selu_([-2])", async () => {
    await f("selu_", [[-2]], [[-1.5201665163040161]]);
});
test("selu_([-1])", async () => {
    await f("selu_", [[-1]], [[-1.1113307476043701]]);
});
test("selu_([-0.5])", async () => {
    await f("selu_", [[-0.5]], [[-0.6917581558227539]]);
});
test("selu_([0])", async () => {
    await f("selu_", [[0]], [[0]]);
});
test("selu_([0.5])", async () => {
    await f("selu_", [[0.5]], [[0.5253505110740662]]);
});
test("selu_([1])", async () => {
    await f("selu_", [[1]], [[1.0507010221481323]]);
});
test("selu_([2])", async () => {
    await f("selu_", [[2]], [[2.1014020442962646]]);
});
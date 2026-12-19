(* Run with wolframscript -file tests/tensor_export.wls path/to/sprreflink.dll *)
lib = ExpandFileName[Last[$ScriptCommandLine]];
contract = LibraryFunctionLoad[lib,
    "sprref_mod_tensor_contract",
    {{LibraryDataType[SparseArray], "Constant"}, {LibraryDataType[SparseArray], "Constant"},
     Integer, {LibraryDataType[List, Integer, 1], "Constant"},
     {LibraryDataType[List, Integer, 1], "Constant"}, Integer},
    {LibraryDataType[SparseArray], Automatic}];
If[Head[contract] =!= LibraryFunction, Exit[1]];

check[a_, b_, pairs_, expected_] := Do[
    result = contract[SparseArray[a], SparseArray[b], 7, pairs[[All, 1]], pairs[[All, 2]], threads];
    If[Head[result] =!= SparseArray || Dimensions[result] =!= Dimensions[expected] ||
        Normal[result] =!= Normal[expected],
        Print["Failed for ", pairs, " with ", threads, " threads. Got ", result];
        Exit[1]],
    {threads, {1, 4}}];

(* Empty rows, non-leading axes and cancellations in a parallel contraction. *)
a = Table[If[Mod[i, 5] == 0, {0, 0, 0}, {i, 0, 2}], {i, 40}];
b = {{{1, 0}, {0, 0}, {3, 0}}, {{0, 4}, {0, 0}, {0, 5}}};
check[a, b, {{2, 2}}, Mod[Table[a[[i]].b[[j]], {i, 40}, {j, 2}], 7]];
check[{{1, 2}, {0, 0}}, {{3, 0}, {2, 0}}, {{2, 1}}, ConstantArray[0, {2, 2}]];
check[b, {{1, 0}, {0, 0}, {2, 1}}, {{2, 1}, {3, 2}}, {0, 5}];
(* Full contraction retains the existing empty matrix convention. *)
x = SparseArray[{{1, 2}}];
Do[
    result = contract[x, x, 7, {1, 2}, {1, 2}, threads];
    If[Head[result] =!= SparseArray || Dimensions[result] =!= {0, 0}, Exit[1]],
    {threads, {1, 4}}];
(* Rational contractions move their ordered COO output into CSR for WXF. *)
ratContract = LibraryFunctionLoad[lib, "sprref_rat_tensor_contract",
    {{LibraryDataType[ByteArray], "Constant"}, {LibraryDataType[ByteArray], "Constant"},
     {LibraryDataType[List, Integer, 1], "Constant"},
     {LibraryDataType[List, Integer, 1], "Constant"}, Integer},
    {LibraryDataType[ByteArray], Automatic}];
left = BinarySerialize[SparseArray[a/3]];
right = BinarySerialize[SparseArray[b/5]];
expected = Table[a[[i]].b[[j]]/15, {i, 40}, {j, 2}];
Do[
    result = BinaryDeserialize[ratContract[left, right, {2}, {2}, threads]];
    If[Head[result] =!= SparseArray || Normal[result] =!= expected, Exit[1]],
    {threads, {1, 4}}];
Print["PASS modular and rational tensor export"];
Exit[0];

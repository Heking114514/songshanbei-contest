"""Load the NineToothed Q tile directly in its QK operand layout."""

import re

SSA = r"%[-.\w]+(?:#\d+)?"
ASSIGN = re.compile(r"(?P<indent>\s*)(?P<result>" + SSA + r") = (?P<statement>.+)")

SHAPE = "128x128xbf16"
DOT = r"#ttg\.dot_op<\{opIdx = 0, parent = (#[\w.]+), kWidth = \d+\}>"
QK = re.compile(r"\btt\.dot\s+(" + SSA + r"),.*: tensor<" + SHAPE + r", " + DOT)
LDS_LOAD = re.compile(
    r"ttg\.local_load (" + SSA + r") : (!ttg\.memdesc<" + SHAPE + r", [^>]+>)"
    r" -> (tensor<" + SHAPE + r", (" + DOT + r")>)(.*)"
)
LDS_ALLOC = re.compile(
    r"ttg\.local_alloc (" + SSA + r") : \(?(tensor<" + SHAPE + r", (#[\w.]+)>)\)?"
    r" -> (!ttg\.memdesc<" + SHAPE + r", [^>]+>).*"
)
VALUES = re.compile(SSA)
BLOCKED = re.compile(r"#blocked\d*\b")
SAFE_OPS = {
    "tt.make_range", "tt.splat", "tt.expand_dims", "tt.broadcast", "tt.addptr",
    "arith.constant", "arith.addi", "arith.subi", "arith.muli", "arith.divsi",
    "arith.divui", "arith.remsi", "arith.remui", "arith.cmpi", "arith.andi",
    "arith.ori", "arith.extsi", "arith.extui", "arith.trunci", "arith.select",
    "arith.shli", "arith.shrui",
}


def retarget_query_load(source):
    lines = source.splitlines()
    definitions = {}
    query_operands = set()
    for index, line in enumerate(lines):
        statement = ASSIGN.fullmatch(line)
        if statement:
            definitions[statement["result"]] = (index, statement)
        dot = QK.search(line)
        if dot:
            query_operands.add(dot[1])
    if len(query_operands) != 1:
        raise ValueError(f"Expected one hoisted QK query: {query_operands}")
    query, = query_operands
    load_index, load = definitions[query]
    load_match = LDS_LOAD.fullmatch(load["statement"])
    if load_match is None:
        raise ValueError("Query operand is not a Q-tile shared-memory load")
    buffer, memory_type, result_type, dot_layout, parent, location = load_match.groups()
    allocation_index, allocation = definitions[buffer]
    alloc_match = LDS_ALLOC.fullmatch(allocation["statement"])
    if alloc_match is None or alloc_match[4] != memory_type:
        raise ValueError("Query allocation and load have different shared-memory types")
    global_query, input_type, encoding, _ = alloc_match.groups()
    global_index, global_load = definitions[global_query]
    if not global_index < allocation_index < load_index or not global_load["statement"].startswith(
            "tt.load "):
        raise ValueError("The hoisted query is not fed by a supported global load")
    if BLOCKED.fullmatch(encoding) is None:
        raise ValueError(f"Unexpected global query encoding: {encoding}")

    skip = {allocation_index, load_index}
    for index, line in enumerate(lines):
        if buffer in VALUES.findall(line) and index not in skip:
            if not line.lstrip().startswith(f"ttg.local_dealloc {buffer} : "):
                raise ValueError(f"Unexpected Q shared-memory consumer: {line}")
            skip.add(index)
    indent = global_load["indent"]
    alias = "#h3_query_operand"
    if alias in source or "%h3_query_address_" in source:
        raise ValueError("Found an existing H3 query layout")
    generated = {}
    converted = []

    def retarget(value):
        if value in generated:
            return generated[value]
        if value not in definitions:
            return value
        index, statement = definitions[value]
        rhs = statement["statement"]
        if "tensor<" not in rhs:
            return value
        if index > global_index or statement["indent"] != indent:
            raise ValueError(f"Non-hoisted tensor dependency: {value}")
        op = rhs.split()[0]
        if op == "ttg.convert_layout":
            before, = VALUES.findall(rhs)
            if len(BLOCKED.findall(rhs)) != 2:
                raise ValueError(f"Unexpected query layout conversion: {rhs}")
            generated[value] = retarget(before)
            return generated[value]
        if op not in SAFE_OPS and value != global_query:
            raise ValueError(f"Unsupported query address operation: {rhs}")
        if op == "arith.constant" and "dense<[" in rhs:
            raise ValueError(f"Nonuniform query address constant: {rhs}")
        if not BLOCKED.search(rhs):
            raise ValueError(f"Unexpected encoding in query address operation: {rhs}")
        rhs = BLOCKED.sub(alias, rhs)
        rhs = VALUES.sub(lambda match: retarget(match[0]), rhs)
        name = query if value == global_query else f"%h3_query_address_{len(converted)}"
        converted.append(f"{indent}{name} = {rhs}")
        generated[value] = name
        return name

    retarget(global_query)
    if any(global_query in VALUES.findall(line) for index, line in enumerate(lines)
           if index not in skip and index != global_index):
        raise ValueError("Another operation consumes the original query load")
    declaration, = (i for i, line in enumerate(lines) if line.startswith(parent + " = "))
    skip.add(global_index)
    output = []
    for index, line in enumerate(lines):
        if index == global_index:
            output.extend(converted)
        if index not in skip:
            output.append(line)
        if index == declaration:
            output.append(f"{alias} = {dot_layout}")
    return "\n".join(output) + "\n"

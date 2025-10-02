"""
Búsqueda de Costo Uniforme (UCS) para planeación de movimiento de inventario
"""

from typing import Tuple, Dict, Optional, List, Set
import heapq
import copy

# CONFIGURACIÓN DEL ESCENARIO
N_ROWS, N_COLS = 4, 4

# Paredes
WALLS: Set[Tuple[int, int]] = set()  # p.ej. {(1,1), (1,2)}

# Estado inicial: R en [2,2], M1 [0,0], M2 [2,0], M3 [0,3]
INITIAL_R: Tuple[int, int] = (2, 2)
INITIAL_M: Dict[str, Tuple[int, int]] = {
    "M1": (0, 0),
    "M2": (2, 0),
    "M3": (0, 3),
}

# OBJETIVO 
GOAL_POS: Dict[str, Tuple[int, int]] = {
    "M1": (3, 0),
    "M2": (3, 1),
    "M3": (3, 2),
}

# Costos no negativos
COST_MOVE = 1
COST_LOAD = 2
COST_UNLOAD = 2

# Mostrar demo visual de la ejecución (True/False)
DEMO_ASCII = True


# UTILIDADES BÁSICAS
def in_bounds(r: int, c: int) -> bool:
    return 0 <= r < N_ROWS and 0 <= c < N_COLS

def vecinas(r: int, c: int):
    for dr, dc in [(-1,0), (1,0), (0,-1), (0,1)]:
        nr, nc = r + dr, c + dc
        if in_bounds(nr, nc) and (nr, nc) not in WALLS:
            yield (nr, nc)

def estado_inicial() -> Tuple[Tuple[int,int], Dict[str,Tuple[int,int]], Optional[str]]:
    # carry = None al inicio
    return (INITIAL_R, copy.deepcopy(INITIAL_M), None)

def es_meta(state) -> bool:
    _, M, _ = state
    for k, gpos in GOAL_POS.items():
        if M.get(k) != gpos:
            return False
    return True

def clave_estado(state) -> Tuple:
    # clave hashable: (R, carry, ((M1,(r,c)), (M2,(r,c)), (M3,(r,c))))
    R, M, carry = state
    mkey = tuple(sorted(M.items(), key=lambda kv: kv[0]))
    return (R, carry, mkey)

def celdas_ocupadas(M: Dict[str, Tuple[int,int]]) -> Set[Tuple[int,int]]:
    # cajas que están en el suelo
    return {pos for pos in M.values() if pos != (-1, -1)}


# SUCESORES
# Acciones: mover, cargar, descargar

def puede_cargar(state) -> Optional[str]:
    R, M, carry = state
    if carry is not None:
        return None
    for nombre, pos in M.items():
        if pos == R:
            return nombre
    return None

def puede_descargar(state) -> bool:
    R, M, carry = state
    if carry is None:
        return False
    if R in WALLS:
        return False
    # no descargar sobre otra caja
    for _, pos in M.items():
        if pos == R:
            return False
    return True

def sucesores(state):
    R, M, carry = state
    succs = []

    # Acción: mover (permitimos pisar celdas con cajas; necesario para poder cargar)
    for nr, nc in vecinas(*R):
        ns_R = (nr, nc)
        ns_M = copy.deepcopy(M)
        ns_carry = carry
        action = f"mover R fila{nr} columna{nc}"
        succs.append(((ns_R, ns_M, ns_carry), action, COST_MOVE))

    # Acción: cargar
    mname = puede_cargar(state)
    if mname is not None:
        ns_R = R
        ns_M = copy.deepcopy(M)
        ns_M[mname] = (-1, -1)   # al cargar, la caja sale del suelo
        ns_carry = mname
        action = f"cargar R {mname} fila{R[0]} columna{R[1]}"
        succs.append(((ns_R, ns_M, ns_carry), action, COST_LOAD))

    # Acción: descargar
    if puede_descargar(state):
        ns_R = R
        ns_M = copy.deepcopy(M)
        ns_M[carry] = R
        ns_carry = None
        action = f"descargar R {carry} fila{R[0]} columna{R[1]}"
        succs.append(((ns_R, ns_M, ns_carry), action, COST_UNLOAD))

    return succs


# UCS (Uniform Cost Search)
def ucs(inicial_state):
    start_key = clave_estado(inicial_state)
    heap = []
    seq = 0
    # heap items: (g_cost, seq, state, plan)
    heapq.heappush(heap, (0, seq, inicial_state, []))
    mejor = {start_key: 0}

    while heap:
        g, _, state, plan = heapq.heappop(heap)
        if es_meta(state):
            return {"cost": g, "plan": plan, "state": state}

        for ns, action, paso in sucesores(state):
            nkey = clave_estado(ns)
            ng = g + paso
            if ng < mejor.get(nkey, float("inf")):
                mejor[nkey] = ng
                seq += 1
                heapq.heappush(heap, (ng, seq, ns, plan + [action]))

    return None

# RENDER ASCII (para pantallazos del reporte)
def render_ascii(state):
    R, M, carry = state
    grid = [["." for _ in range(N_COLS)] for _ in range(N_ROWS)]

    # paredes
    for (wr, wc) in WALLS:
        grid[wr][wc] = "#"

    # cajas en el suelo
    for nombre, pos in M.items():
        if pos != (-1, -1):
            r, c = pos
            grid[r][c] = nombre

    # robot
    rr, rc = R
    if carry is None:
        cell = grid[rr][rc]
        # si hay algo en la celda, mostramos "R/" para ver superposición
        if cell == ".":
            grid[rr][rc] = "R"
        else:
            grid[rr][rc] = f"R/{cell}"
    else:
        # robot con carga se marca como R[carga]
        grid[rr][rc] = f"R[{carry}]"

    # impresión
    print("-" * (N_COLS * 6))
    for r in range(N_ROWS):
        row = ""
        for c in range(N_COLS):
            row += f"{str(grid[r][c]):<6}"
        print(row)
    print("-" * (N_COLS * 6))


def simular_plan(inicial_state, plan: List[str]):
    state = copy.deepcopy(inicial_state)
    print("\n[DEMO] Estado inicial")
    render_ascii(state)
    for i, action in enumerate(plan, 1):
        state = aplicar_accion(state, action)
        print(f"\n[DEMO] Paso {i:02d}: {action}")
        render_ascii(state)
    return state


def aplicar_accion(state, action: str):
    # action es una cadena como:
    # "mover R filaX columnaY"  |  "cargar R M1 filaX columnaY"  |  "descargar R M1 filaX columnaY"
    R, M, carry = state
    tokens = action.split()

    if tokens[0] == "mover":
        # mover R filaX columnaY
        fila = int(tokens[2].replace("fila", ""))
        col = int(tokens[3].replace("columna", ""))
        return ((fila, col), copy.deepcopy(M), carry)

    if tokens[0] == "cargar":
        # cargar R M1 filaX columnaY
        caja = tokens[2]
        # validación mínima: robot en misma celda
        M2 = copy.deepcopy(M)
        M2[caja] = (-1, -1)
        return (R, M2, caja)

    if tokens[0] == "descargar":
        # descargar R M1 filaX columnaY
        caja = tokens[2]
        M2 = copy.deepcopy(M)
        M2[caja] = R
        return (R, M2, None)

    raise ValueError(f"Acción no reconocida: {action}")


# ============================================================
# MAIN
# ============================================================
def main():
    print("=== UCS: Planeación de robot en almacén (funciones puras) ===")
    print(f"Grid: {N_ROWS}x{N_COLS}")
    print(f"Paredes: {sorted(list(WALLS))}")
    print(f"Costos -> mover:{COST_MOVE}, cargar:{COST_LOAD}, descargar:{COST_UNLOAD}")
    print("Estado inicial:")
    print(f"  R  -> {INITIAL_R}")
    for k, v in INITIAL_M.items():
        print(f"  {k} -> {v}")
    print("Estado objetivo:")
    for k, v in GOAL_POS.items():
        print(f"  {k} -> {v}")

    start = estado_inicial()
    result = ucs(start)

    if result is None:
        print("\nNo se encontró plan.")
        return

    print("\n== PLAN ENCONTRADO (costo mínimo) ==")
    for i, act in enumerate(result["plan"], 1):
        print(f"{i:02d}. {act}")

    print("\n== RESUMEN ==")
    print(f"Costo total: {result['cost']}")
    print(f"Longitud del plan: {len(result['plan'])}")

    if DEMO_ASCII:
        simular_plan(start, result["plan"])

if __name__ == "__main__":
    main()

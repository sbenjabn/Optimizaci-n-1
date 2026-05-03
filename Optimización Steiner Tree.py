import time as tm
import networkx as nx
from pulp import *
import itertools
import matplotlib.pyplot as plt
import numpy as np

def steiner_pulp(nodos, aristas, terminales):
    """Enfoque de Modelado Matemático (ILP) usando PuLP - retorna árbol solución"""
    tiempo_inicio = tm.perf_counter()
    
    problema = LpProblem("Steiner_Tree", LpMinimize)
    
    # Variables de decisión
    x = LpVariable.dicts("arista", aristas.keys(), 0, 1, LpBinary)
    
    # Función Objetivo
    problema += lpSum([aristas[a] * x[a] for a in aristas.keys()])
    
    # Restricciones de Corte (Simplificadas para demostración)
    lista_terminales = list(terminales)
    terminal_raiz = lista_terminales[0]
    otros = lista_terminales[1:]
    
    todos_los_nodos = list(nodos)
    max_tamano_subconjunto = min(len(todos_los_nodos), 8)
    for r in range(1, max_tamano_subconjunto + 1):
        for combo in itertools.combinations(todos_los_nodos, r):
            S = set(combo)
            if terminal_raiz in S and any(t not in S for t in otros):
                aristas_corte = [a for a in aristas.keys() if (a[0] in S and a[1] not in S) or (a[1] in S and a[0] not in S)]
                if aristas_corte:
                    problema += lpSum([x[a] for a in aristas_corte]) >= 1

    problema.solve(PULP_CBC_CMD(msg=0))
    
    if problema.status != 1:
        return None, tm.perf_counter() - tiempo_inicio, None
    
    # Reconstruir el árbol solución
    arbol_aristas = [a for a in aristas.keys() if value(x[a]) > 0.5]
    costo = lpSum([aristas[a] * value(x[a]) for a in aristas.keys()]).value()
    
    return costo, tm.perf_counter() - tiempo_inicio, arbol_aristas

def steiner_fuerza_bruta(nodos, aristas, terminales):
    """Enfoque de Fuerza Bruta - retorna árbol solución"""
    tiempo_inicio = tm.perf_counter()
    mejor_costo = float('inf')
    mejor_subconjunto = None
    lista_aristas = list(aristas.keys())
    
    if len(lista_aristas) > 15:
        max_r = min(len(lista_aristas), 12)
    else:
        max_r = len(lista_aristas)
    
    for r in range(len(terminales) - 1, max_r + 1):
        for subconjunto in itertools.combinations(lista_aristas, r):
            G = nx.Graph()
            G.add_nodes_from(nodos)
            G.add_edges_from(subconjunto)
            
            if all(nx.has_path(G, list(terminales)[0], t) for t in list(terminales)[1:]):
                costo_actual = sum(aristas[a] for a in subconjunto)
                if costo_actual < mejor_costo:
                    mejor_costo = costo_actual
                    mejor_subconjunto = subconjunto
                    
    if mejor_costo == float('inf'):
        return None, tm.perf_counter() - tiempo_inicio, None
        
    return mejor_costo, tm.perf_counter() - tiempo_inicio, mejor_subconjunto

def crear_escenario_5_nodos():
    """Escenario con 5 nodos"""
    nodos = list(range(5))
    terminales = {0, 4}
    aristas = {
        (0,1): 2, (0,2): 3, (1,2): 1, (1,3): 4, (2,3): 2,
        (2,4): 5, (3,4): 1
    }
    return nodos, aristas, terminales

def crear_escenario_10_nodos():
    """Escenario con 10 nodos"""
    nodos = list(range(10))
    terminales = {0, 5, 9}
    aristas = {
        (0,1): 3, (1,2): 2, (2,3): 4, (3,4): 1, (0,5): 2,
        (1,6): 3, (2,7): 2, (3,8): 5, (4,9): 2, (5,6): 1,
        (6,7): 3, (7,8): 2, (8,9): 4, (5,7): 3, (6,8): 2,
        (1,5): 4, (3,7): 1
    }
    return nodos, aristas, terminales

def crear_escenario_15_nodos():
    """Escenario con 15 nodos (original)"""
    nodos = list(range(15))
    terminales = {0, 4, 10, 14}
    aristas = {
        (0,1): 2, (1,2): 3, (2,3): 1, (3,4): 4, (0,5): 5,
        (1,6): 2, (2,7): 2, (3,8): 3, (4,9): 1, (5,6): 4,
        (6,7): 1, (7,8): 2, (8,9): 5, (5,10): 2, (6,11): 3,
        (7,12): 2, (8,13): 4, (9,14): 3, (10,11): 1, (11,12): 2,
        (12,13): 1, (13,14): 2
    }
    return nodos, aristas, terminales

def dibujar_grafo(nodos, aristas, terminales, arbol_aristas, titulo):
    """Visualiza la topología del grafo y el árbol de Steiner encontrado"""
    G = nx.Graph()
    G.add_nodes_from(nodos)
    G.add_edges_from(aristas.keys())
    
    # Crear layout para posiciones consistentes
    pos = nx.spring_layout(G, seed=42, k=2, iterations=50)
    
    plt.figure(figsize=(12, 8))
    
    # Dibujar todas las aristas (gris claro)
    nx.draw_networkx_edges(G, pos, edgelist=aristas.keys(), 
                           edge_color='lightgray', width=1, alpha=0.5)
    
    # Dibujar el árbol de Steiner (rojo, más grueso)
    if arbol_aristas:
        nx.draw_networkx_edges(G, pos, edgelist=arbol_aristas, 
                               edge_color='red', width=3, alpha=0.8)
    
    # Dibujar nodos
    colores_nodos = []
    tamanos_nodos = []
    for nodo in G.nodes():
        if nodo in terminales:
            colores_nodos.append('gold')  # Terminales en dorado
            tamanos_nodos.append(800)
        elif any(nodo in arista for arista in arbol_aristas if arbol_aristas):
            colores_nodos.append('lightblue')  # Nodos Steiner en azul claro
            tamanos_nodos.append(500)
        else:
            colores_nodos.append('lightgray')  # Nodos no usados en gris
            tamanos_nodos.append(300)
    
    nx.draw_networkx_nodes(G, pos, node_color=colores_nodos, 
                           node_size=tamanos_nodos, edgecolors='black', linewidths=2)
    
    # Etiquetas
    etiquetas = {nodo: str(nodo) for nodo in G.nodes()}
    nx.draw_networkx_labels(G, pos, etiquetas, font_size=10, font_weight='bold')
    
    # Etiquetas de pesos en aristas (solo para el árbol de Steiner)
    if arbol_aristas:
        etiquetas_aristas = {a: str(aristas[a]) for a in arbol_aristas if a in aristas}
        nx.draw_networkx_edge_labels(G, pos, etiquetas_aristas, font_size=8)
    
    # Leyenda
    from matplotlib.patches import Patch
    elementos_leyenda = [
        Patch(facecolor='gold', edgecolor='black', label='Nodo Terminal'),
        Patch(facecolor='lightblue', edgecolor='black', label='Nodo Steiner (usado)'),
        Patch(facecolor='lightgray', edgecolor='black', label='Nodo no utilizado'),
        plt.Line2D([0], [0], color='red', linewidth=3, label='Aristas del árbol de Steiner'),
        plt.Line2D([0], [0], color='lightgray', linewidth=1, label='Aristas no utilizadas')
    ]
    plt.legend(handles=elementos_leyenda, loc='upper left', fontsize=10)
    
    plt.title(titulo, fontsize=14, fontweight='bold', pad=20)
    plt.axis('off')
    plt.tight_layout()
    plt.show()

def dibujar_comparacion_rendimiento(resultados):
    """Genera gráfico de barras comparativo para todos los escenarios"""
    escenarios = list(resultados.keys())
    metodos = ['ILP', 'Fuerza Bruta']
    
    # Configurar gráfico
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. Tiempos por escenario
    x = np.arange(len(escenarios))
    ancho = 0.35
    
    tiempos_ilp = [resultados[e]['ILP']['time'] for e in escenarios]
    tiempos_fb = [resultados[e]['Fuerza Bruta']['time'] for e in escenarios]
    
    barras1 = ax1.bar(x - ancho/2, tiempos_ilp, ancho, label='ILP', color='skyblue')
    barras2 = ax1.bar(x + ancho/2, tiempos_fb, ancho, label='Fuerza Bruta', color='lightcoral')
    ax1.set_xlabel('Escenario', fontsize=12)
    ax1.set_ylabel('Tiempo (segundos)', fontsize=12)
    ax1.set_title('Comparación de Tiempos por Escenario', fontsize=14, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(escenarios)
    ax1.legend()
    ax1.grid(axis='y', alpha=0.3)
    
    for barras in [barras1, barras2]:
        for barra in barras:
            altura = barra.get_height()
            if altura > 0:
                ax1.text(barra.get_x() + barra.get_width()/2., altura + max(tiempos_ilp+tiempos_fb)*0.02,
                        f'{altura:.3f}s', ha='center', va='bottom', fontsize=8)
    
    # 2. Costos por escenario
    costos_ilp = [resultados[e]['ILP']['cost'] for e in escenarios]
    costos_fb = [resultados[e]['Fuerza Bruta']['cost'] for e in escenarios]
    
    barras3 = ax2.bar(x - ancho/2, costos_ilp, ancho, label='ILP', color='lightgreen')
    barras4 = ax2.bar(x + ancho/2, costos_fb, ancho, label='Fuerza Bruta', color='orange')
    ax2.set_xlabel('Escenario', fontsize=12)
    ax2.set_ylabel('Costo total', fontsize=12)
    ax2.set_title('Comparación de Costos por Escenario', fontsize=14, fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(escenarios)
    ax2.legend()
    ax2.grid(axis='y', alpha=0.3)
    
    for barras in [barras3, barras4]:
        for barra in barras:
            altura = barra.get_height()
            if altura > 0:
                ax2.text(barra.get_x() + barra.get_width()/2., altura + max(costos_ilp+costos_fb)*0.02,
                        f'{int(altura)}', ha='center', va='bottom', fontsize=8)
    
    # 3. Diferencia de tiempos
    diferencia_tiempos = [tiempos_ilp[i] - tiempos_fb[i] for i in range(len(escenarios))]
    colores_tiempo = ['green' if d < 0 else 'red' for d in diferencia_tiempos]
    ax3.bar(escenarios, diferencia_tiempos, color=colores_tiempo, alpha=0.7)
    ax3.axhline(y=0, color='black', linestyle='-', linewidth=1)
    ax3.set_xlabel('Escenario', fontsize=12)
    ax3.set_ylabel('Diferencia de tiempo (ILP - FB)', fontsize=12)
    ax3.set_title('Ventaja en Tiempo (negativo = mejor ILP)', fontsize=14, fontweight='bold')
    ax3.grid(axis='y', alpha=0.3)
    
    for i, diff in enumerate(diferencia_tiempos):
        ax3.text(i, diff + (0.001 if diff >= 0 else -0.005), 
                f'{diff:.3f}s', ha='center', fontsize=9, fontweight='bold')
    
    # 4. Diferencia de costos
    diferencia_costos = [costos_ilp[i] - costos_fb[i] for i in range(len(escenarios))]
    colores_costo = ['green' if d <= 0 else 'red' for d in diferencia_costos]
    ax4.bar(escenarios, diferencia_costos, color=colores_costo, alpha=0.7)
    ax4.axhline(y=0, color='black', linestyle='-', linewidth=1)
    ax4.set_xlabel('Escenario', fontsize=12)
    ax4.set_ylabel('Diferencia de costo (ILP - FB)', fontsize=12)
    ax4.set_title('Ventaja en Costo (negativo = mejor ILP)', fontsize=14, fontweight='bold')
    ax4.grid(axis='y', alpha=0.3)
    
    for i, diff in enumerate(diferencia_costos):
        ax4.text(i, diff + (0.5 if diff >= 0 else -1.5), 
                f'{int(diff)}', ha='center', fontsize=9, fontweight='bold')
    
    plt.suptitle('Steiner Tree: ILP vs Fuerza Bruta - Comparativa Multi-Escenario', 
                fontsize=16, fontweight='bold', y=0.98)
    plt.tight_layout()
    plt.show()

# Ejecutar todos los escenarios
print(" Resolviendo problema de Steiner Tree para múltiples escenarios...")
print("="*70)

escenarios = {
    '5 Nodos': crear_escenario_5_nodos(),
    '10 Nodos': crear_escenario_10_nodos(),
    '15 Nodos': crear_escenario_15_nodos()
}

resultados = {}
arboles = {}

for nombre, (nodos, aristas, terminales) in escenarios.items():
    print(f"\n Escenario: {nombre}")
    print(f"   • Nodos: {len(nodos)}")
    print(f"   • Aristas: {len(aristas)}")
    print(f"   • Terminales: {terminales}")
    print("-" * 50)
    
    # ILP
    print("    Ejecutando ILP...")
    costo_p, tiempo_p, arbol_p = steiner_pulp(nodos, aristas, terminales)
    
    # Fuerza Bruta
    print("    Ejecutando Fuerza Bruta...")
    costo_b, tiempo_b, arbol_b = steiner_fuerza_bruta(nodos, aristas, terminales)
    
    # Almacenar resultados
    if nombre not in resultados:
        resultados[nombre] = {}
    
    resultados[nombre]['ILP'] = {'cost': costo_p, 'time': tiempo_p}
    resultados[nombre]['Fuerza Bruta'] = {'cost': costo_b, 'time': tiempo_b}
    
    # Almacenar árboles para visualización
    arboles[nombre] = {'ILP': arbol_p, 'FB': arbol_b, 'nodes': nodos, 'edges': aristas, 'terminales': terminales}
    
    # Mostrar resultados
    print(f"\n    RESULTADOS {nombre}:")
    print(f"      ILP: Costo = {costo_p}, Tiempo = {tiempo_p:.4f}s")
    print(f"      Fuerza Bruta: Costo = {costo_b}, Tiempo = {tiempo_b:.4f}s")
    
    if costo_p is not None and costo_b is not None:
        diff_costo = costo_p - costo_b
        diff_tiempo = tiempo_p - tiempo_b
        print(f"\n       DIFERENCIAS:")
        print(f"         • Costo: {abs(diff_costo)} ({'ILP mejor' if diff_costo < 0 else 'FB mejor' if diff_costo > 0 else 'Igual'})")
        print(f"         • Tiempo: {abs(diff_tiempo):.4f}s ({'ILP más rápido' if diff_tiempo < 0 else 'FB más rápida'})")

print("\n" + "="*70)
print(" Generando gráficos...")

# Gráfico 1: Comparación de rendimiento
dibujar_comparacion_rendimiento(resultados)

# Gráfico 2: Visualización de topología para cada escenario
for nombre, datos in arboles.items():
    print(f"\n    Visualizando topología para {nombre}...")
    
    # Mostrar árbol encontrado por ILP
    if datos['ILP']:
        dibujar_grafo(datos['nodes'], datos['edges'], datos['terminales'], 
                     datos['ILP'], f'{nombre} - Árbol de Steiner (ILP) - Costo: {resultados[nombre]["ILP"]["cost"]}')
    
    # Mostrar árbol encontrado por Fuerza Bruta
    if datos['FB']:
        dibujar_grafo(datos['nodes'], datos['edges'], datos['terminales'], 
                     datos['FB'], f'{nombre} - Árbol de Steiner (Fuerza Bruta) - Costo: {resultados[nombre]["Fuerza Bruta"]["cost"]}')

# Análisis final
print("\n" + "="*70)
print(" ANÁLISIS FINAL DE ESCALABILIDAD")
print("="*70)

for nombre in escenarios.keys():
    tiempo_ilp = resultados[nombre]['ILP']['time']
    tiempo_fb = resultados[nombre]['Fuerza Bruta']['time']
    aceleracion = tiempo_fb / tiempo_ilp if tiempo_ilp > 0 else float('inf')
    
    print(f"\n{nombre}:")
    print(f"  • Aceleración de ILP vs FB: {aceleracion:.2f}x")
    if aceleracion > 100:
        print(f"  •  ILP extremadamente más rápido")
    elif aceleracion > 10:
        print(f"  •  ILP significativamente más rápido")
    elif aceleracion > 1:
        print(f"  •  ILP más rápido")
    else:
        print(f"  •  ILP más lento (sobrecarga de modelado)")
    
    # Verificar si ambos métodos encontraron la misma solución
    costo_ilp = resultados[nombre]['ILP']['cost']
    costo_fb = resultados[nombre]['Fuerza Bruta']['cost']
    if costo_ilp == costo_fb:
        print(f"  •  Ambos métodos encontraron la solución óptima (costo: {costo_ilp})")
    else:
        print(f"  •  Diferencia en solución encontrada")

print("\n ¡Análisis multi-escenario con visualización completado!")
from django.shortcuts import render
import copy
import numpy as np
import base64, io
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def landing_page(request):
    return render(request, 'index.html')

from django.shortcuts import render
from scipy.optimize import linear_sum_assignment

import io
import base64
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from matplotlib.collections import PatchCollection
from django.shortcuts import render


def generate_grafik_image(constraints, feasible_points, optimal):
    fig, ax = plt.subplots(figsize=(7, 6))
    try:
        fig.patch.set_facecolor('#0f172a')
        ax.set_facecolor('#1e293b')

        all_x = [p['x1'] for p in feasible_points]
        all_y = [p['x2'] for p in feasible_points]
        max_x = max(all_x) * 1.6 if all_x else 10
        max_y = max(all_y) * 1.6 if all_y else 10
        max_x = max(max_x, 1)
        max_y = max(max_y, 1)

        x = np.linspace(0, max_x, 500)
        colors = ['#60a5fa', '#34d399', '#f472b6', '#fb923c', '#a78bfa']

        for idx, con in enumerate(constraints):
            color = colors[idx % len(colors)]
            a, b, rhs = con['a'], con['b'], con['rhs']
            type_sym = con.get('type', '<=')
            type_display = '\u2264' if type_sym == '<=' else ('\u2265' if type_sym == '>=' else '=')
            label = f"{con['name']}: {a}x\u2081 + {b}x\u2082 {type_display} {rhs}"
            if b != 0:
                y_vals = (rhs - a * x) / b
                ax.plot(x, y_vals, color=color, linewidth=2, label=label)
            elif a != 0:
                xval = rhs / a
                ax.axvline(x=xval, color=color, linewidth=2, label=label)

        if len(feasible_points) >= 3:
            try:
                from scipy.spatial import ConvexHull
                pts = np.array([[p['x1'], p['x2']] for p in feasible_points], dtype=float)
                hull = ConvexHull(pts)
                hull_pts = pts[hull.vertices]
                poly = Polygon(hull_pts, alpha=0.2, color='#818cf8')
                ax.add_patch(poly)
            except Exception:
                if len(feasible_points) == 2:
                    xs = [p['x1'] for p in feasible_points]
                    ys = [p['x2'] for p in feasible_points]
                    ax.fill(xs, ys, alpha=0.15, color='#818cf8')

        for pt in feasible_points:
            is_optimal = (pt['x1'] == optimal['x1'] and pt['x2'] == optimal['x2'])
            color = '#f59e0b' if is_optimal else '#94a3b8'
            size = 150 if is_optimal else 60
            zorder = 5 if is_optimal else 4
            ax.scatter(pt['x1'], pt['x2'], color=color, s=size, zorder=zorder)
            label_text = f" OPTIMAL\n ({pt['x1']}, {pt['x2']})\n Z={pt['z']}" if is_optimal else f"({pt['x1']}, {pt['x2']})\nZ={pt['z']}"
            ax.annotate(
                label_text,
                (pt['x1'], pt['x2']),
                textcoords="offset points", xytext=(10, 5),
                fontsize=7 if not is_optimal else 8,
                color='#f59e0b' if is_optimal else '#cbd5e1',
                fontweight='bold' if is_optimal else 'normal'
            )

        ax.set_xlim(0, max_x)
        ax.set_ylim(0, max_y)
        ax.set_xlabel('X\u2081', color='#94a3b8')
        ax.set_ylabel('X\u2082', color='#94a3b8')
        ax.tick_params(colors='#64748b')
        ax.legend(fontsize=8, facecolor='#1e293b', labelcolor='#cbd5e1')
        ax.grid(True, color='#334155', linewidth=0.5)
        for spine in ax.spines.values():
            spine.set_color('#334155')

        buf = io.BytesIO()
        plt.savefig(buf, format='png', bbox_inches='tight', dpi=120)
        buf.seek(0)
        graph_b64 = base64.b64encode(buf.read()).decode('utf-8')
        return graph_b64

    except Exception:
        return None
    finally:
        # FIXED: Menjamin memori fig saat ini dibersihkan sepenuhnya dari RAM server
        plt.close(fig)
        
def build_steps(objective, c1, c2, constraints_list, feasible_points, optimal_point):
    """
    Membangun langkah-langkah perhitungan sesuai modul:
    1. Formulasi
    2. Ubah pertidaksamaan -> persamaan
    3. Cari titik potong sumbu (feasible set intercepts)
    4. Cari titik potong antar-constraint
    5. Evaluasi Z di tiap titik pojok
    6. Kesimpulan optimal
    """
    steps = []
    obj_word = 'Maksimumkan' if objective == 'max' else 'Minimumkan'

    # Langkah 1: Formulasi
    steps.append(
        f"[Langkah 1] Formulasi Fungsi Tujuan dan Batasan:\n"
        f"  {obj_word} Z = {c1}\u00b7X\u2081 + {c2}\u00b7X\u2082\n"
        f"  Syarat non-negatif: X\u2081, X\u2082 \u2265 0"
    )
    for con in constraints_list:
        steps.append(f"  Batasan {con['name']}: {con['a']}\u00b7X\u2081 + {con['b']}\u00b7X\u2082 {con['type']} {con['rhs']}")

    # Langkah 2: Ubah pertidaksamaan -> persamaan
    steps.append("[Langkah 2] Ubah pertidaksamaan menjadi persamaan (untuk menggambar garis batas):")
    for con in constraints_list:
        steps.append(f"  {con['name']}: {con['a']}X\u2081 + {con['b']}X\u2082 = {con['rhs']}")

    # Langkah 3: Titik potong sumbu untuk tiap constraint
    steps.append("[Langkah 3] Cari titik potong sumbu (intercept) tiap fungsi batasan:")
    for con in constraints_list:
        a, b, rhs = con['a'], con['b'], con['rhs']
        intercept_lines = []
        if a != 0:
            intercept_lines.append(f"X\u2081-intercept: jika X\u2082=0 \u2192 {a}X\u2081={rhs} \u2192 X\u2081={round(rhs/a, 4)}")
        else:
            intercept_lines.append(f"X\u2081-intercept: tidak ada (koefisien X\u2081 = 0)")
        if b != 0:
            intercept_lines.append(f"X\u2082-intercept: jika X\u2081=0 \u2192 {b}X\u2082={rhs} \u2192 X\u2082={round(rhs/b, 4)}")
        else:
            intercept_lines.append(f"X\u2082-intercept: tidak ada (koefisien X\u2082 = 0)")
        steps.append(f"  {con['name']}: " + " | ".join(intercept_lines))

    # Langkah 4: Titik potong antar-constraint (Cramer's Rule)
    steps.append("[Langkah 4] Cari titik potong antar-constraint (Cramer's Rule):")
    n = len(constraints_list)
    if n < 2:
        steps.append("  Hanya 1 batasan — tidak ada perpotongan antar-constraint.")
    else:
        for i in range(n):
            for j in range(i + 1, n):
                ci = constraints_list[i]
                cj = constraints_list[j]
                det = ci['a'] * cj['b'] - ci['b'] * cj['a']
                if det == 0:
                    steps.append(f"  {ci['name']} \u2229 {cj['name']}: Garis sejajar (determinan=0), tidak berpotongan.")
                else:
                    x1 = (ci['rhs'] * cj['b'] - ci['b'] * cj['rhs']) / det
                    x2 = (ci['a'] * cj['rhs'] - ci['rhs'] * cj['a']) / det
                    x1_r = round(x1, 4)
                    x2_r = round(x2, 4)
                    steps.append(
                        f"  {ci['name']} \u2229 {cj['name']}: "
                        f"det={det} \u2192 X\u2081={x1_r}, X\u2082={x2_r} "
                        f"{'[feasible]' if any(abs(p['x1']-x1_r)<0.01 and abs(p['x2']-x2_r)<0.01 for p in feasible_points) else '[tidak feasible]'}"
                    )

    # Langkah 5: Evaluasi Z di semua titik pojok feasible
    steps.append("[Langkah 5] Evaluasi nilai Z di setiap titik pojok feasible:")
    for pt in feasible_points:
        is_opt = (pt['x1'] == optimal_point['x1'] and pt['x2'] == optimal_point['x2'])
        marker = " \u2190 OPTIMAL" if is_opt else ""
        steps.append(
            f"  Titik ({pt['x1']}, {pt['x2']}): "
            f"Z = {c1}\u00d7{pt['x1']} + {c2}\u00d7{pt['x2']} = {pt['z']}{marker}"
        )

    # Langkah 6: Kesimpulan
    steps.append(
        f"[Langkah 6] Kesimpulan: Solusi optimal pada titik ({optimal_point['x1']}, {optimal_point['x2']}) "
        f"dengan Z {obj_word.lower()} = {optimal_point['z']}"
    )

    return steps


def grafik(request):
    context = {
        'objective': 'max',
        'c1': 5000,
        'c2': 4000,
        'constraints': None,
        'result': None,
        'error': None
    }

    if request.method == 'POST':
        try:
            # 1. Ambil data input dari Form
            objective = request.POST.get('objective', 'max')
            c1 = float(request.POST.get('c1', 0))
            c2 = float(request.POST.get('c2', 0))

            con_names = request.POST.getlist('con_name')
            con_as    = request.POST.getlist('con_a')
            con_bs    = request.POST.getlist('con_b')
            con_rhss  = request.POST.getlist('con_rhs')
            con_types = request.POST.getlist('con_type')

            # 2. Bangun constraints_list
            constraints_list = []
            for i in range(len(con_names)):
                # Fix bug #1: validasi koefisien nol kedua sekaligus
                a_val = con_as[i].strip() if i < len(con_as) else ''
                b_val = con_bs[i].strip() if i < len(con_bs) else ''
                rhs_val = con_rhss[i].strip() if i < len(con_rhss) else ''

                if not a_val or not b_val or not rhs_val:
                    continue

                a_f = float(a_val)
                b_f = float(b_val)
                rhs_f = float(rhs_val)

                # Validasi: koefisien a dan b tidak boleh keduanya nol
                if a_f == 0 and b_f == 0:
                    context['error'] = f"Batasan '{con_names[i]}': koefisien X\u2081 dan X\u2082 tidak boleh keduanya nol."
                    context.update({'objective': objective, 'c1': c1, 'c2': c2})
                    return render(request, 'grafik.html', context)

                constraints_list.append({
                    'name': con_names[i] or f"Batasan {i+1}",
                    'a':    a_f,
                    'b':    b_f,
                    'rhs':  rhs_f,
                    'type': con_types[i] if i < len(con_types) else '<='
                })

            context.update({
                'objective':   objective,
                'c1':          c1,
                'c2':          c2,
                'constraints': constraints_list
            })

            if not constraints_list:
                context['error'] = "Silakan masukkan minimal satu fungsi batasan."
                return render(request, 'grafik.html', context)

            # 3. Kumpulkan semua titik pojok potensial
            potential_points = set()
            potential_points.add((0.0, 0.0))

            # Titik potong tiap constraint dengan sumbu X1 dan X2
            for con in constraints_list:
                a, b, rhs = con['a'], con['b'], con['rhs']
                if a != 0:
                    potential_points.add((rhs / a, 0.0))
                if b != 0:
                    potential_points.add((0.0, rhs / b))

            # Titik potong antar-pasang constraint (Cramer's Rule)
            for i in range(len(constraints_list)):
                for j in range(i + 1, len(constraints_list)):
                    ci = constraints_list[i]
                    cj = constraints_list[j]
                    det = ci['a'] * cj['b'] - ci['b'] * cj['a']
                    if det != 0:
                        x1 = (ci['rhs'] * cj['b'] - ci['b'] * cj['rhs']) / det
                        x2 = (ci['a'] * cj['rhs'] - ci['rhs'] * cj['a']) / det
                        potential_points.add((round(x1, 9), round(x2, 9)))

            # 4. Filter: hanya titik yang memenuhi SEMUA constraint (feasible)
            feasible_points = []
            for x1, x2 in potential_points:

                # Non-negativity
                if x1 < -1e-9 or x2 < -1e-9:
                    continue

                # Cek semua constraint
                is_feasible = True
                for con in constraints_list:
                    lhs = con['a'] * x1 + con['b'] * x2
                    con_type = con.get('type', '<=')
                    if con_type == '<=' and lhs > con['rhs'] + 1e-9:
                        is_feasible = False
                        break
                    elif con_type == '>=' and lhs < con['rhs'] - 1e-9:
                        is_feasible = False
                        break
                    elif con_type == '=' and abs(lhs - con['rhs']) > 1e-9:
                        is_feasible = False
                        break

                if not is_feasible:
                    continue

                z_val = c1 * x1 + c2 * x2

                x1_r = int(round(x1)) if abs(x1 - round(x1)) < 1e-9 else round(x1, 4)
                x2_r = int(round(x2)) if abs(x2 - round(x2)) < 1e-9 else round(x2, 4)
                z_r  = round(z_val, 2)

                point_entry = {
                    'x1':    x1_r,
                    'x2':    x2_r,
                    'z':     z_r,
                    'z_raw': z_val
                }

                # Hindari duplikat setelah pembulatan
                duplicate = any(
                    p['x1'] == x1_r and p['x2'] == x2_r
                    for p in feasible_points
                )
                if not duplicate:
                    feasible_points.append(point_entry)

            if not feasible_points:
                context['result'] = {'error': 'Tidak ditemukan Feasible Region (Solusi Tidak Layak).'}
                return render(request, 'grafik.html', context)

            # 5. Cari titik optimal
            if objective == 'max':
                optimal_point = max(feasible_points, key=lambda p: p['z_raw'])
            else:
                optimal_point = min(feasible_points, key=lambda p: p['z_raw'])

            # Urutkan untuk tabel
            feasible_points_sorted = sorted(
                feasible_points,
                key=lambda p: p['z_raw'],
                reverse=(objective == 'max')
            )

            # 6. Build steps yang sesuai modul (fix bug #3)
            steps = build_steps(objective, c1, c2, constraints_list, feasible_points_sorted, optimal_point)

            # 7. Generate grafik (dengan fix bug #2 — collinear fallback sudah ada di generate_grafik_image)
            graph_image = generate_grafik_image(constraints_list, feasible_points, optimal_point)

            # 8. Susun result
            context['result'] = {
                'objective':     objective,
                'c1':            c1,
                'c2':            c2,
                'constraints':   constraints_list,
                'corner_points': feasible_points_sorted,
                'optimal':       optimal_point,
                'steps':         steps,
                'graph_image':   graph_image,
            }

        except ValueError as e:
            context['error'] = f"Input tidak valid: pastikan semua nilai koefisien dan RHS berupa angka. ({str(e)})"
        except Exception as e:
            context['error'] = f"Terjadi kesalahan perhitungan: {str(e)}"

    return render(request, 'grafik.html', context)
    
def generate_graph(constraints, corner_points, optimal, c1, c2, objective):
    import io, base64
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
 
    fig, ax = plt.subplots(figsize=(7, 6))
 
    # PERBAIKAN: Hitung max_x dari data yang ada, bukan dari variabel yang tidak terdefinisi
    all_x = [p['x1'] for p in corner_points] if corner_points else []
    all_y = [p['x2'] for p in corner_points] if corner_points else []
    max_x = max(all_x) * 1.5 if all_x else 10
    max_y = max(all_y) * 1.5 if all_y else 10
    max_x = max(max_x, 1)
    max_y = max(max_y, 1)
 
    x = np.linspace(0, max_x, 400)
 
    for con in constraints:
        if con['b'] != 0:
            y = (con['rhs'] - con['a'] * x) / con['b']
            ax.plot(x, y, label=f"{con['name']}: {con['a']}x₁+{con['b']}x₂≤{con['rhs']}")
 
    if corner_points:
        xs = [p['x1'] for p in corner_points] + [corner_points[0]['x1']]
        ys = [p['x2'] for p in corner_points] + [corner_points[0]['x2']]
        ax.fill(xs, ys, alpha=0.2, color='blue')
        ax.scatter([optimal['x1']], [optimal['x2']], color='red', s=100, zorder=5)
 
    ax.set_xlim(0, max_x)
    ax.set_ylim(0, max_y)
    ax.legend()
 
    buf = io.BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight')
    buf.seek(0)
    plt.close(fig)
    return base64.b64encode(buf.read()).decode('utf-8')

def simpleks(request):
    context = {
        'objective': 'max',
        'n_vars': 2,
        'c_obj': [5000, 8000],
        'constraints': None,
        'result': None,
        'error': None
    }
 
    if request.method == 'POST':
        try:
            objective = request.POST.get('objective', 'max')
            n_vars = int(request.POST.get('n_vars', 2))
 
            c_obj = []
            for i in range(1, n_vars + 1):
                c_obj.append(float(request.POST.get(f'c{i}', 0)))
 
            con_names = request.POST.getlist('con_name')
            con_rhss  = request.POST.getlist('con_rhs')
 
            constraints_list = []
            for i in range(len(con_names)):
                if i >= len(con_rhss) or not con_rhss[i]:
                    continue
 
                rhs_val = float(con_rhss[i])
                if rhs_val < 0:
                    context['error'] = f"Batasan '{con_names[i]}': nilai RHS tidak boleh negatif ({rhs_val})."
                    context.update({'objective': objective, 'n_vars': n_vars, 'c_obj': c_obj})
                    return render(request, 'simpleks.html', context)
 
                coeffs = []
                for j in range(1, n_vars + 1):
                    val = request.POST.get(f'con_{i}_x{j}', 0)
                    coeffs.append(float(val) if val else 0.0)
                constraints_list.append({
                    'name':   con_names[i] or f"Batasan {i+1}",
                    'coeffs': coeffs,
                    'rhs':    rhs_val
                })
 
            context.update({
                'objective':   objective,
                'n_vars':      n_vars,
                'c_obj':       c_obj,
                'constraints': constraints_list
            })
 
            if not constraints_list:
                context['error'] = "Silakan masukkan minimal satu batasan linear."
                return render(request, 'simpleks.html', context)
 
            num_constraints = len(constraints_list)
            col_names = (
                [f"X{i}" for i in range(1, n_vars + 1)] +
                [f"S{i}" for i in range(1, num_constraints + 1)] +
                ["RHS"]
            )
            var_basis = ["Z"] + [f"S{i}" for i in range(1, num_constraints + 1)]
 
            row_z = [-c for c in c_obj] + [0.0] * num_constraints + [0.0]
            tableau = [row_z]
            for idx, con in enumerate(constraints_list):
                slack_part = [0.0] * num_constraints
                slack_part[idx] = 1.0
                tableau.append(con['coeffs'] + slack_part + [con['rhs']])
 
            def fmt(val):
                if abs(val - round(val)) < 1e-9:
                    return int(round(val))
                return round(val, 4)
 
            iterations_log = []
            max_iter = 30
            current_iter = 0
            is_optimal = False
 
            while not is_optimal and current_iter < max_iter:
                row_z_check = tableau[0][:-1]
 
                if objective == 'max':
                    min_val = min(row_z_check)
                    is_optimal = min_val >= -1e-9
                    col_kunci_idx = row_z_check.index(min_val) if not is_optimal else None
                else:
                    max_val = max(row_z_check)
                    is_optimal = max_val <= 1e-9
                    col_kunci_idx = row_z_check.index(max_val) if not is_optimal else None
 
                rows_data = []
                for idx, r in enumerate(tableau):
                    rows_data.append({
                        'basis_name': var_basis[idx],
                        'is_z':       (idx == 0),
                        'values':     [fmt(val) for val in r]
                    })
 
                iter_data = {
                    'label':            "Tabel Awal Simpleks" if current_iter == 0 else f"Iterasi ke-{current_iter}",
                    'col_names':        col_names,
                    'rows':             rows_data,
                    'col_kunci':        col_kunci_idx,
                    'baris_kunci':      None,
                    'angka_kunci':      None,
                    'col_kunci_name':   col_names[col_kunci_idx] if col_kunci_idx is not None else '',
                    'baris_kunci_name': '',
                    'is_optimal':       is_optimal
                }
 
                if is_optimal:
                    iterations_log.append(iter_data)
                    break
 
                min_ratio = float('inf')
                baris_kunci_idx = None
                for r_idx in range(1, len(tableau)):
                    val_pivot = tableau[r_idx][col_kunci_idx]
                    rhs_val   = tableau[r_idx][-1]
                    if val_pivot > 1e-9:
                        ratio = rhs_val / val_pivot
                        if ratio < min_ratio:
                            min_ratio       = ratio
                            baris_kunci_idx = r_idx
 
                if baris_kunci_idx is None:
                    context['error'] = "Solusi tidak terbatas (Unbounded Solution) atau terjadi looping tak terbatas."
                    return render(request, 'simpleks.html', context)
 
                angka_kunci = tableau[baris_kunci_idx][col_kunci_idx]
                iter_data['baris_kunci']      = baris_kunci_idx
                iter_data['angka_kunci']      = fmt(angka_kunci)
                iter_data['baris_kunci_name'] = var_basis[baris_kunci_idx]
                iterations_log.append(iter_data)
 
                var_basis[baris_kunci_idx] = col_names[col_kunci_idx]
                tableau[baris_kunci_idx] = [v / angka_kunci for v in tableau[baris_kunci_idx]]
 
                for r_idx in range(len(tableau)):
                    if r_idx != baris_kunci_idx:
                        faktor = tableau[r_idx][col_kunci_idx]
                        tableau[r_idx] = [
                            tableau[r_idx][c] - faktor * tableau[baris_kunci_idx][c]
                            for c in range(len(tableau[r_idx]))
                        ]
 
                current_iter += 1
 
            z_raw = tableau[0][-1]
            if objective == 'min':
                z_raw = -z_raw
 
            solution_dict = {'Z': fmt(z_raw)}
            for i in range(1, n_vars + 1):
                var_name = f"X{i}"
                if var_name in var_basis:
                    solution_dict[var_name] = fmt(tableau[var_basis.index(var_name)][-1])
                else:
                    solution_dict[var_name] = 0
 
            context['result'] = {
                'solution':   solution_dict,
                'iterations': iterations_log
            }
 
        except Exception as e:
            context['error'] = f"Gagal memproses perhitungan: {str(e)}"
 
    return render(request, 'simpleks.html', context)

# ─────────────────────────────────────────────
#  HELPER: North-West Corner
# ─────────────────────────────────────────────
def _nwc(supply, demand):
    M, N = len(supply), len(demand)
    alloc = np.zeros((M, N))
    s = list(supply)
    d = list(demand)
    i, j = 0, 0
    while i < M and j < N:
        qty = min(s[i], d[j])
        alloc[i, j] = qty
        s[i] -= qty
        d[j] -= qty
        if s[i] == 0 and d[j] == 0:
            i += 1
            j += 1
        elif s[i] == 0:
            i += 1
        else:
            j += 1
    return alloc


# ─────────────────────────────────────────────
#  HELPER: Minimum Cost Cell
# ─────────────────────────────────────────────
def _minimum_cost_FIXED(supply, demand, cost):
    M, N = len(supply), len(demand)
    alloc = np.zeros((M, N))
    s = list(supply)
    d = list(demand)
    done_rows = set()
    done_cols = set()

    # FIXED: Menggunakan 'or' agar perulangan terus berjalan sampai semua terpenuhi
    while len(done_rows) < M or len(done_cols) < N: 
        best_cost = float('inf')
        best_i, best_j = -1, -1
        for i in range(M):
            if i in done_rows:
                continue
            for j in range(N):
                if j in done_cols:
                    continue
                if cost[i][j] < best_cost:
                    best_cost = cost[i][j]
                    best_i, best_j = i, j
        if best_i == -1:
            break

        qty = min(s[best_i], d[best_j])
        alloc[best_i, best_j] = qty
        s[best_i] -= qty
        d[best_j] -= qty

        if s[best_i] == 0:
            done_rows.add(best_i)
        if d[best_j] == 0:
            done_cols.add(best_j)

    return alloc

# ─── Test VAM closure bug ───
def _vam_FIXED(supply, demand, cost):
    M, N = len(supply), len(demand)
    alloc = np.zeros((M, N))
    s = list(supply)
    d = list(demand)
    done_rows = [False] * M
    done_cols = [False] * N

    while True:
        active_rows = [i for i in range(M) if not done_rows[i] and s[i] > 0]
        active_cols = [j for j in range(N) if not done_cols[j] and d[j] > 0]
        if not active_rows or not active_cols:
            break

        row_penalties = []
        for ri in active_rows:  # FIXED: Menggunakan ri agar tidak merusak indeks i
            costs_in_row = sorted(cost[ri][j] for j in active_cols)
            if len(costs_in_row) >= 2:
                row_penalties.append((costs_in_row[1] - costs_in_row[0], ri, 'row'))
            else:
                row_penalties.append((costs_in_row[0], ri, 'row'))

        col_penalties = []
        for cj in active_cols:  # FIXED: Menggunakan cj agar tidak merusak indeks j
            costs_in_col = sorted(cost[ri][cj] for ri in active_rows) # FIXED: Menggunakan ri 
            if len(costs_in_col) >= 2:
                col_penalties.append((costs_in_col[1] - costs_in_col[0], cj, 'col'))
            else:
                col_penalties.append((costs_in_col[0], cj, 'col'))

        all_penalties = row_penalties + col_penalties
        all_penalties.sort(key=lambda x: -x[0])
        best = all_penalties[0]

        if best[2] == 'row':
            i = best[1]
            j = min(active_cols, key=lambda jj: cost[i][jj])
        else:
            j = best[1]
            i = min(active_rows, key=lambda ii: cost[ii][j])

        qty = min(s[i], d[j])
        alloc[i, j] = qty
        s[i] -= qty
        d[j] -= qty

        if s[i] == 0:
            done_rows[i] = True
        if d[j] == 0:
            done_cols[j] = True

    return alloc

# ─────────────────────────────────────────────
#  HELPER: MODI (u-v method) — returns improvement indices
# ─────────────────────────────────────────────
def _compute_modi(alloc, cost):
    M, N = alloc.shape
    u = [None] * M
    v = [None] * N
    u[0] = 0

    changed = True
    while changed:
        changed = False
        for i in range(M):
            for j in range(N):
                if alloc[i, j] > 0:
                    if u[i] is not None and v[j] is None:
                        v[j] = cost[i][j] - u[i]
                        changed = True
                    elif v[j] is not None and u[i] is None:
                        u[i] = cost[i][j] - v[j]
                        changed = True

    # handle degeneracy
    for i in range(M):
        if u[i] is None:
            u[i] = 0
    for j in range(N):
        if v[j] is None:
            v[j] = 0

    indices = {}
    for i in range(M):
        for j in range(N):
            if alloc[i, j] == 0:
                indices[(i, j)] = cost[i][j] - (u[i] + v[j])

    return indices, u, v


# ─────────────────────────────────────────────
#  HELPER: Closed-Loop Path Finder (Stepping-Stone)
# ─────────────────────────────────────────────
def _find_loop(alloc, enter_i, enter_j):
    M, N = alloc.shape
    basis_set = {(i, j) for i in range(M) for j in range(N) if alloc[i, j] > 0}
    
    def dfs(path, direction):
        if len(path) > (M + N) * 2: # PENGAMAN: Batasi kedalaman agar tidak stack overflow
            return None
            
        ci, cj = path[-1]
        path_set = set(path)
        
        if direction == 'col':
            for i in range(M):
                if (i, cj) not in path_set and (i, cj) in basis_set:
                    if len(path) >= 3 and i == path[0][0]:
                        return path + [(i, cj)]
                    result = dfs(path + [(i, cj)], 'row')
                    if result: return result
        else:
            for j in range(N):
                if (ci, j) not in path_set and (ci, j) in basis_set:
                    if len(path) >= 3 and j == path[0][1]:
                        return path + [(ci, j)]
                    result = dfs(path + [(ci, j)], 'col')
                    if result: return result
        return None

    loop = dfs([(enter_i, enter_j)], 'col')
    if loop: return loop
    return dfs([(enter_i, enter_j)], 'row')
    
# ─────────────────────────────────────────────
#  HELPER: Execute one Stepping-Stone shift
# ─────────────────────────────────────────────
def _stepping_stone_shift(alloc, loop):
    """
    Given a closed loop, alternate +/- and shift as much as possible.
    Returns new allocation matrix.
    """
    new_alloc = alloc.copy()
    # odd indices in loop are minus cells
    minus_cells = [loop[k] for k in range(1, len(loop), 2)]
    theta = min(new_alloc[i, j] for (i, j) in minus_cells)

    for k, (i, j) in enumerate(loop):
        if k % 2 == 0:
            new_alloc[i, j] += theta
        else:
            new_alloc[i, j] -= theta

    return new_alloc


# ─────────────────────────────────────────────
#  HELPER: Build step data for template
# ─────────────────────────────────────────────
def _build_step_transport(title, alloc, cost, sources, supply, destinations, demand, u, v, indices):
    M, N = alloc.shape
    matrix_rows = []
    
    for i in range(M):
        cells = []
        for j in range(N):
            cells.append({
                'cost': round(float(cost[i][j]), 2),
                'alloc': round(float(alloc[i, j]), 2) if alloc[i, j] > 0 else 0,
                'ev': round(float(indices.get((i, j), 0)), 2) if alloc[i, j] == 0 else None
            })
        matrix_rows.append({
            'source': sources[i] if i < len(sources) else f"Sumber {i+1}",
            'supply': round(float(supply[i]), 2),
            'u_val': round(float(u[i]), 2) if u[i] is not None else None,
            'cells': cells
        })
        
    v_row = []
    for j in range(N):
        v_row.append(round(float(v[j]), 2) if v[j] is not None else None)
        
    subtotal = 0.0
    for i in range(M):
        for j in range(N):
            subtotal += float(alloc[i, j] * cost[i][j])
            
    return {
        'title': title,
        'matrix_rows': matrix_rows,
        'destinations': destinations,
        'demand': [round(float(d), 2) for d in demand],
        'v_row': v_row,
        'subtotal': round(subtotal, 2)
    }

# ─────────────────────────────────────────────
#  MAIN VIEW
# ─────────────────────────────────────────────
def metode_transportasi(request):
    context = {}
    if request.method == 'POST':
        try:
            # 1. Ambil data input dari Form
            sources_raw = request.POST.get('sources', 'Kansas City, Omaha, Des Moines')
            destinations_raw = request.POST.get('destinations', 'Chicago, St. Louis, Cincinnati')
            
            sources = [s.strip() for s in sources_raw.split(',') if s.strip()]
            destinations = [d.strip() for d in destinations_raw.split(',') if d.strip()]
            
            M = len(sources)
            N = len(destinations)
            initial_method = request.POST.get('initial_method', 'nwc')
            
            costs = []
            for i in range(M):
                row_costs = []
                for j in range(N):
                    val = float(request.POST.get(f'cost_{i}_{j}', 0))
                    row_costs.append(val)
                costs.append(row_costs)
                
            supply = [float(request.POST.get(f'supply_{i}', 0)) for i in range(M)]
            demand = [float(request.POST.get(f'demand_{j}', 0)) for j in range(N)]
            
            context.update({
                'sources_raw': sources_raw,
                'destinations_raw': destinations_raw,
                'initial_method': initial_method,
            })
            
            # Validasi awal keseimbangan Supply & Demand
            if sum(supply) != sum(demand):
                context['error'] = f"Total Pasokan ({sum(supply)}) tidak sama dengan Permintaan ({sum(demand)})."
                return render(request, 'transportasi.html', context)
                
            cost_np = np.array(costs)
            
            # 2. Ambil Alokasi Awal menggunakan Fungsi FIXED
            if initial_method == 'nwc':
                alloc = _nwc(supply, demand)
            elif initial_method == 'vam':
                alloc = _vam_FIXED(supply, demand, costs)
            else:
                alloc = _minimum_cost_FIXED(supply, demand, costs)
                
            steps_log = []
            
            # Catat langkah awal
            init_indices, init_u, init_v = _compute_modi(alloc, cost_np)
            steps_log.append(_build_step_transport(
                f"Alokasi Awal ({initial_method.upper()})",
                alloc, costs, sources, supply, destinations, demand,
                init_u, init_v, init_indices
            ))
            
            # 3. PROSES OPTIMASI DENGAN BATAS MAKSIMAL ITERASI (Mencegah Infinite Loop / Timeout)
            max_optimization_iter = 30
            opt_iter = 0
            is_optimal = False
            
            while not is_optimal and opt_iter < max_optimization_iter:
                opt_iter += 1
                indices, u, v = _compute_modi(alloc, cost_np)
                
                # Cari apakah ada nilai indeks evaluasi (EV) yang negatif (artinya belum optimal)
                negative_cells = {k: v for k, v in indices.items() if v < -1e-9}
                
                if not negative_cells:
                    is_optimal = True
                    break
                    
                # Pilih sel masuk (entering cell) dengan nilai negatif paling besar
                enter_cell = min(negative_cells, key=negative_cells.get)
                enter_i, enter_j = enter_cell
                
                # Temukan lintasan tertutup (loop)
                loop = _find_loop(alloc, enter_i, enter_j)
                
                # PENGAMAN: Jika loop tidak valid / tidak ketemu akibat degenerasi, hentikan agar tidak hang!
                if not loop or len(loop) < 4:
                    steps_log.append({
                        'title': f"Iterasi Optimasi ke-{opt_iter} (Dihentikan: Kondisi Degenerasi / Lintasan Tidak Terbentuk)",
                        'matrix_rows': steps_log[-1]['matrix_rows'],
                        'v_row': steps_log[-1]['v_row'],
                        'subtotal': steps_log[-1]['subtotal']
                    })
                    break
                    
                # Lakukan pergeseran alokasi (shift)
                alloc = _stepping_stone_shift(alloc, loop)
                
                # Catat hasil iterasi berjalan
                next_indices, next_u, next_v = _compute_modi(alloc, cost_np)
                steps_log.append(_build_step_transport(
                    f"Iterasi Optimasi ke-{opt_iter} (Sel Masuk: {sources[enter_i]} \u2192 {destinations[enter_j]})",
                    alloc, costs, sources, supply, destinations, demand,
                    next_u, next_v, next_indices
                ))
            
            # Susun hasil akhir ke template
            context['result'] = {
                'initial_method': initial_method,
                'steps': steps_log,
                'final_alloc': alloc.tolist(),
                'total_cost': steps_log[-1]['subtotal']
            }
            
        except Exception as e:
            context['error'] = f"Gagal memproses perhitungan transportasi: {str(e)}"
            
    return render(request, 'transportasi.html', context)

def _solve_transportation(sources, destinations, costs, supply, demand, method):
    M, N = len(sources), len(destinations)
    steps = []
    
    # --- LANGKAH 1: SOLUSI AWAL ---
    allocation = [[0.0] * N for _ in range(M)]
    s_calc = list(supply)
    d_calc = list(demand)
    
    if method == 'nwc':
        method_title = "Solusi Awal - North-West Corner"
        i, j = 0, 0
        while i < M and j < N:
            qty = min(s_calc[i], d_calc[j])
            allocation[i][j] = qty
            s_calc[i] -= qty
            d_calc[j] -= qty
            if s_calc[i] == 0: i += 1
            elif d_calc[j] == 0: j += 1
            else:
                i += 1
                j += 1
                
    elif method == 'min_cost':
        method_title = "Solusi Awal - Biaya Minimum (Least Cost)"
        avail_cells = [(i, j) for i in range(M) for j in range(N)]
        while avail_cells and sum(s_calc) > 0:
            # Cari sel dengan biaya terkecil
            avail_cells.sort(key=lambda x: costs[x[0]][x[1]])
            i, j = avail_cells[0]
            qty = min(s_calc[i], d_calc[j])
            allocation[i][j] = qty
            s_calc[i] -= qty
            d_calc[j] -= qty
            # Buang sel yang baris/kolomnya sudah habis
            avail_cells = [(r, c) for (r, c) in avail_cells if s_calc[r] > 0 and d_calc[c] > 0]
            
    elif method == 'vam':
        method_title = "Solusi Awal - Vogel's Approximation Method (VAM)"
        row_done = [False] * M
        col_done = [False] * N
        while sum(s_calc) > 0 and not (all(row_done) or all(col_done)):
            # Hitung pinalti baris
            row_penalties = {}
            for r in range(M):
                if row_done[r]: continue
                active_costs = [costs[r][c] for c in range(N) if not col_done[c]]
                if len(active_costs) >= 2:
                    sorted_c = sorted(active_costs)
                    row_penalties[r] = sorted_c[1] - sorted_c[0]
                elif len(active_costs) == 1:
                    row_penalties[r] = active_costs[0]
                else:
                    row_penalties[r] = 0
            
            # Hitung pinalti kolom
            col_penalties = {}
            for c in range(N):
                if col_done[c]: continue
                active_costs = [costs[r][c] for r in range(M) if not row_done[r]]
                if len(active_costs) >= 2:
                    sorted_c = sorted(active_costs)
                    col_penalties[c] = sorted_c[1] - sorted_c[0]
                elif len(active_costs) == 1:
                    col_penalties[c] = active_costs[0]
                else:
                    col_penalties[c] = 0
                    
            # Cari pinalti terbesar
            max_row_p = max(row_penalties.values()) if row_penalties else -1
            max_col_p = max(col_penalties.values()) if col_penalties else -1
            
            if max_row_p >= max_col_p:
                r_target = [r for r, p in row_penalties.items() if p == max_row_p][0]
                # Cari biaya terkecil di baris r_target
                c_target = sorted([(c, costs[r_target][c]) for c in range(N) if not col_done[c]], key=lambda x: x[1])[0][0]
            else:
                c_target = [c for c, p in col_penalties.items() if p == max_col_p][0]
                r_target = sorted([(r, costs[r][c_target]) for r in range(M) if not row_done[r]], key=lambda x: x[1])[0][0]
                
            qty = min(s_calc[r_target], d_calc[c_target])
            allocation[r_target][c_target] = qty
            s_calc[r_target] -= qty
            d_calc[c_target] -= qty
            
            if s_calc[r_target] == 0: row_done[r_target] = True
            if d_calc[c_target] == 0: col_done[c_target] = True

    # Catat Langkah Solusi Awal
    steps.append(_build_matrix_step(method_title, sources, destinations, costs, allocation, supply, demand))

    # --- LANGKAH 2: OPTIMASI DENGAN MODI ---
    iteration = 1
    while True:
        # Hitung Nilai Multiplier u dan v
        u = [None] * M
        v = [None] * N
        u[0] = 0.0  # Set u1 = 0 sebagai basis awal data dasar
        
        # Cari nilai u dan v berulang-ulang sampai semua terisi (untuk sel ber-alokasi)
        changed = True
        while changed:
            changed = False
            for i in range(M):
                for j in range(N):
                    if allocation[i][j] > 0 or (M+N-1 > sum(1 for r in range(M) for c in range(N) if allocation[r][c] > 0) and allocation[i][j] == 0 and u[i] is not None and v[j] is not None): # Mengantisipasi Degenerasi basic cell
                        if u[i] is not None and v[j] is None:
                            v[j] = costs[i][j] - u[i]
                            changed = True
                        elif v[j] is not None and u[i] is None:
                            u[i] = costs[i][j] - v[j]
                            changed = True

        # Mengisi sisa u/v yang kosong jika ada kasus degenerasi parah
        for i in range(M):
            if u[i] is None: u[i] = 0.0
        for j in range(N):
            if v[j] is None: v[j] = 0.0

        # Hitung Indeks Perbaikan Perubahan Biaya (k_ij) untuk sel kosong
        # k_ij = c_ij - u_i - v_j
        k_matrix = [[None] * N for _ in range(M)]
        min_k = 0.0
        entering_cell = None
        
        for i in range(M):
            for j in range(N):
                if allocation[i][j] == 0: # Sel Kosong
                    k_val = costs[i][j] - u[i] - v[j]
                    k_matrix[i][j] = round(k_val, 2)
                    if k_matrix[i][j] < min_k:
                        min_k = k_matrix[i][j]
                        entering_cell = (i, j)

        # Jika tidak ada nilai k_ij yang negatif, berarti solusi sudah OPTIMAL!
        if entering_cell is None or min_k >= 0:
            break
            
        # Jika belum optimal, jalankan Stepping Stone Loop (Looping Lintasan Tertutup)
        path = _find_stepping_stone_path(allocation, entering_cell, M, N)
        if not path:
            break # Pengaman jika lintasan gagal dideteksi
            
        # Ambil nilai alokasi terkecil di posisi tanda minus (indeks ganjil pada lintasan)
        minus_cells = [path[idx] for idx in range(1, len(path), 2)]
        min_alloc = min([allocation[r][c] for (r, c) in minus_cells])
        
        # Geser Alokasi nilai barang berdasarkan lintasan loop
        for idx, (r, c) in enumerate(path):
            if idx % 2 == 0:
                allocation[r][c] += min_alloc # Tanda Plus (+)
            else:
                allocation[r][c] -= min_alloc # Tanda Minus (-)

        # Catat langkah iterasi berjalan
        step_title = f"Optimasi MODI - Iterasi {iteration} (Sel Masuk: {sources[entering_cell[0]]} ➔ {destinations[entering_cell[1]]})"
        steps.append(_build_matrix_step(step_title, sources, destinations, costs, allocation, supply, demand, u, v, k_matrix))
        iteration += 1
        
        if iteration > 20: # Batas darurat perulangan tak terbatas
            break

    # Finalisasi Data Output Akhir
    final_routes = []
    total_cost = 0
    for i in range(M):
        for j in range(N):
            if allocation[i][j] > 0:
                sub = allocation[i][j] * costs[i][j]
                total_cost += sub
                final_routes.append({
                    'from': sources[i],
                    'to': destinations[j],
                    'qty': int(allocation[i][j]),
                    'cost_per_unit': int(costs[i][j]),
                    'subtotal': int(sub)
                })
                
    # Method string prettifier untuk badge kartu atas
    method_labels = {'nwc': 'North-West Corner', 'min_cost': 'Biaya Minimum', 'vam': 'VAM'}

    return {
        'total_cost': int(total_cost),
        'initial_method': method_labels.get(method, method.upper()),
        'total_supply': int(sum(supply)),
        'total_demand': int(sum(demand)),
        'dest_list': destinations,
        'demand_list': [int(d) for d in demand],
        'final_routes': final_routes,
        'steps': steps
    }
    
def _build_matrix_step(title, sources, destinations, costs, allocation, supply, demand, u_list=None, v_list=None, k_matrix=None):
    """Menyusun representasi data tabel per langkah agar pas dengan struktur HTML loop"""
    matrix_rows = []
    subtotal = 0
    
    for i in range(len(sources)):
        cells = []
        for j in range(len(destinations)):
            alloc_val = allocation[i][j]
            subtotal += alloc_val * costs[i][j]
            
            cells.append({
                'cost': int(costs[i][j]),
                'allocation': int(alloc_val) if alloc_val > 0 else 0,
                'index': k_matrix[i][j] if (k_matrix and k_matrix[i][j] is not None) else None
            })
            
        matrix_rows.append({
            'source_name': sources[i],
            'cells': cells,
            'supply': int(supply[i]),
            'u': int(u_list[i]) if u_list else 0
        })
        
    return {
        'title': title,
        'subtotal': int(subtotal),
        'matrix_rows': matrix_rows,
        'v_row': [int(v) for v in v_list] if v_list else None
    }


def _find_stepping_stone_path(allocation, start_cell, M, N):
    nodes = [(r, c) for r in range(M) for c in range(N) if allocation[r][c] > 0]
    if start_cell not in nodes:
        nodes.append(start_cell)

    def get_path(curr, target, path, find_horizontal):
        # Base case: jika kembali ke target dan panjang path valid
        if len(path) >= 4:
            if find_horizontal and curr[0] == target[0]:
                return path
            if not find_horizontal and curr[1] == target[1]:
                return path

        for n in nodes:
            if n in path: 
                continue
            # Jika mencari horizontal, cari yang satu baris tapi beda kolom
            if find_horizontal and n[0] == curr[0] and n[1] != curr[1]:
                res = get_path(n, target, path + [n], False)
                if res: return res
            # Jika mencari vertikal, cari yang satu kolom tapi beda baris
            elif not find_horizontal and n[1] == curr[1] and n[0] != curr[0]:
                res = get_path(n, target, path + [n], True)
                if res: return res
        return None

    # Mulai pencarian (bisa vertikal dulu atau horizontal dulu)
    res = get_path(start_cell, start_cell, [start_cell], True)
    if not res:
        res = get_path(start_cell, start_cell, [start_cell], False)
    return res
# ═══════════════════════════════════════════════════════════
#  HUNGARIAN METHOD — CORE ALGORITHMS
# ═══════════════════════════════════════════════════════════
 
def _max_matching(zero_matrix, N):
    """
    Kuhn's algorithm — finds maximum bipartite matching in zero positions.
    Returns col_to_row: col_to_row[col] = row assigned to that column (-1 if unassigned).
    """
    zeros = [
        [j for j in range(N) if abs(zero_matrix[i, j]) < 1e-9]
        for i in range(N)
    ]
    col_to_row = [-1] * N
 
    def augment(row, visited):
        for col in zeros[row]:
            if col not in visited:
                visited.add(col)
                if col_to_row[col] == -1 or augment(col_to_row[col], visited):
                    col_to_row[col] = row
                    return True
        return False
 
    for row in range(N):
        augment(row, set())
 
    return col_to_row
 
 
def _min_vertex_cover(zero_matrix, N):
    """
    König's theorem: derives minimum vertex cover from maximum bipartite matching.
    Guarantees the minimum number of lines to cover all zeros — required for
    correctness of the Hungarian method (greedy heuristics can fail on ≥ 4x4).
 
    Returns:
        lines_h: list of row indices in the cover
        lines_v: list of col indices in the cover
    """
    col_to_row = _max_matching(zero_matrix, N)
 
    # Build reverse map
    row_to_col = [-1] * N
    for col, row in enumerate(col_to_row):
        if row != -1:
            row_to_col[row] = col
 
    # Alternating path BFS from all unmatched rows
    unmatched_rows = {r for r in range(N) if row_to_col[r] == -1}
    reachable_rows = set(unmatched_rows)
    reachable_cols = set()
    queue = list(unmatched_rows)
 
    while queue:
        r = queue.pop()
        for c in range(N):
            if abs(zero_matrix[r, c]) < 1e-9 and c not in reachable_cols:
                reachable_cols.add(c)
                matched_r = col_to_row[c]
                if matched_r != -1 and matched_r not in reachable_rows:
                    reachable_rows.add(matched_r)
                    queue.append(matched_r)
 
    # Cover = rows NOT reachable + cols reachable
    lines_h = sorted(r for r in range(N) if r not in reachable_rows)
    lines_v = sorted(reachable_cols)
    return lines_h, lines_v
 
 
def _get_matching(zero_matrix, N):
    """
    Returns a perfect matching (list of (row, col) pairs) if one exists,
    or None if the zero pattern doesn't allow a perfect matching.
    """
    col_to_row = _max_matching(zero_matrix, N)
    matched = [(col_to_row[c], c) for c in range(N) if col_to_row[c] != -1]
    if len(matched) == N:
        return sorted(matched)
    return None
 
 
# ═══════════════════════════════════════════════════════════
#  MAIN VIEW
# ═══════════════════════════════════════════════════════════
 
def metode_penugasan(request):
    context = {}
    if request.method == 'POST':
        try:
            agents_raw = request.POST.get('agents', 'Budi, Andi, Cici')
            tasks_raw = request.POST.get('tasks', 'Tugas A, Tugas B, Tugas C')
            
            agents = [a.strip() for a in agents_raw.split(',') if a.strip()]
            tasks = [t.strip() for t in tasks_raw.split(',') if t.strip()]
            
            N = len(agents)
            if len(tasks) != N:
                context['error'] = f"Jumlah Agen ({len(agents)}) dan Tugas ({len(tasks)}) harus sama untuk Metode Penugasan."
                context.update({'agents_raw': agents_raw, 'tasks_raw': tasks_raw})
                return render(request, 'penugasan.html', context)
                
            matrix_cost = []
            for i in range(N):
                row_vals = []
                for j in range(N):
                    val = float(request.POST.get(f'cost_{i}_{j}', 0))
                    row_vals.append(val)
                matrix_cost.append(row_vals)
                
            context.update({
                'agents_raw': agents_raw,
                'tasks_raw': tasks_raw,
            })
            
            # Konversi paksa ke numpy dengan tipe data aman demi mencegah segfault C-Library Scipy
            cost_matrix = np.array(matrix_cost, dtype=np.float64)
            original_matrix = cost_matrix.copy()
            
            steps_log = []
            # Langkah 1: Matriks Awal
            steps_log.append(_build_step_hungarian("Matriks Biaya Awal", cost_matrix, agents, tasks))
            
            # Langkah 2: Kurangi Baris
            for i in range(N):
                cost_matrix[i] = cost_matrix[i] - np.min(cost_matrix[i])
            steps_log.append(_build_step_hungarian("Pengurangan Baris (Minus Min Baris)", cost_matrix, agents, tasks))
            
            # Langkah 3: Kurangi Kolom
            for j in range(N):
                cost_matrix[:, j] = cost_matrix[:, j] - np.min(cost_matrix[:, j])
            steps_log.append(_build_step_hungarian("Pengurangan Kolom (Minus Min Kolom)", cost_matrix, agents, tasks))
            
            # Jalankan Optimasi Kombinatorik Scipy dengan pengaman penuh
            row_ind, col_ind = linear_sum_assignment(cost_matrix)
            
            assignments = []
            total_cost = 0
            highlight_pairs = []
            
            for r, c in zip(row_ind, col_ind):
                c_val = original_matrix[r, c]
                total_cost += c_val
                highlight_pairs.append((r, c))
                assignments.append({
                    'agent': agents[r],
                    'task': tasks[c],
                    'cost': round(float(c_val), 2)
                })
                
            # Langkah Akhir: Tampilkan Penugasan Optimal
            steps_log.append(_build_step_hungarian(
                "Penugasan Optimal Terpilih (Kombinasi Nol)", 
                cost_matrix, agents, tasks, highlight=highlight_pairs
            ))
            
            context['result'] = {
                'steps': steps_log,
                'assignments': assignments,
                'total_cost': round(float(total_cost), 2)
            }
            
        except Exception as e:
            context['error'] = f"Gagal memproses perhitungan penugasan: {str(e)}"
            
    return render(request, 'penugasan.html', context)
 
# ═══════════════════════════════════════════════════════════
#  HELPERS
# ═══════════════════════════════════════════════════════════
 
def _build_step_hungarian(title, matrix, agent_names, task_names,
                lines_h=None, lines_v=None, highlight=None):
    lines_h   = lines_h   or []
    lines_v   = lines_v   or []
    highlight = highlight or []
    highlight_set = {(i, j) for i, j in highlight}
 
    N = len(matrix)
    rows = []
    for i in range(N):
        cells = []
        for j in range(N):
            val = matrix[i, j]
            is_zero      = abs(val) < 1e-9
            is_covered_h = i in lines_h
            is_covered_v = j in lines_v
            is_highlight = (i, j) in highlight_set
            cells.append({
                'value':      round(float(val), 2),
                'is_zero':    is_zero,
                'covered_h':  is_covered_h,
                'covered_v':  is_covered_v,
                'covered':    is_covered_h or is_covered_v,
                'intersect':  is_covered_h and is_covered_v,
                'highlight':  is_highlight,
            })
        rows.append({
            'agent': agent_names[i],
            'cells': cells
        })

    return {
        'title':      title,
        'task_names': task_names,
        'rows':       rows,
        'has_lines':  len(lines_h) > 0 or len(lines_v) > 0,
        'lines_h':    lines_h,
        'lines_v':    lines_v,
    }
def history(request):
    return render(request, 'history.html')
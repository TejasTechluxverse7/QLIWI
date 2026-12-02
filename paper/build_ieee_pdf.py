"""Generate an IEEE two-column conference PDF (`paper/qliwi_ieee.pdf`) from verified QLIWI results."""

from __future__ import annotations

import base64
from io import BytesIO
from pathlib import Path
import shutil
import subprocess
import tempfile

import fitz
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PAPER_DIR = Path(__file__).resolve().parent
ROOT_DIR = PAPER_DIR.parent
PRES_DIR = ROOT_DIR / "artifacts" / "presentation"
OUT_PDF = PAPER_DIR / "qliwi_ieee.pdf"


def eq_svg_data_uri(tex: str, fontsize: float = 9.5) -> str:
    """Render a LaTeX math expression to an inline base64 SVG via Matplotlib STIX mathtext."""
    plt.rcParams["mathtext.fontset"] = "stix"
    plt.rcParams["svg.fonttype"] = "path"
    fig = plt.figure(figsize=(6.0, 0.8), dpi=96)
    fig.patch.set_alpha(0.0)
    fig.text(0.5, 0.5, tex, fontsize=fontsize, ha="center", va="center", color="#000000", linespacing=1.35)
    buf = BytesIO()
    fig.savefig(buf, format="svg", bbox_inches="tight", pad_inches=0.03, transparent=True)
    plt.close(fig)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/svg+xml;base64,{b64}"


def img_data_uri(filename: str) -> str:
    """Embed a 300-DPI PNG figure from artifacts/presentation as a data URI."""
    path = PRES_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Missing figure file: {path}")
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def find_browser() -> str:
    """Locate Chrome or Edge executable on Windows for headless @page PDF printing."""
    candidates = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        shutil.which("chrome") or "",
        shutil.which("msedge") or "",
    ]
    for c in candidates:
        if c and Path(c).exists():
            return c
    raise RuntimeError("Neither Google Chrome nor Microsoft Edge was found for headless PDF printing.")


def build_html() -> str:
    eq1 = eq_svg_data_uri(
        r"$H^{\mathrm{LOS}}_{u,k}(0) = \frac{(m+1) A_{\mathrm{pd}}}{2\pi d_{u,k}^2} \cos^m(\phi_{u,k}) \, T_s \, g(\psi_{u,k}) \cos(\psi_{u,k}) \, \mathbf{1}_{[0<\psi_{u,k}\leq \Psi_c]}$",
        fontsize=8.6,
    )
    eq2 = eq_svg_data_uri(
        r"$\sigma_{\mathrm{shot},u,k}^2 = 2 q \left( R_{\mathrm{pd}} \sum_{j=1}^K P_j H^{\mathrm{LOS}}_{u,j} + I_{\mathrm{bg}} I_2 \right) B_n$",
        fontsize=9.2,
    )
    eq3 = eq_svg_data_uri(
        r"$\sigma_{\mathrm{th}}^2 = \frac{8\pi k_B T_k}{G_{\mathrm{ol}}} \eta_A I_2 B_n^2 + \frac{16\pi^2 k_B T_k \Gamma}{g_m} \eta_A^2 I_3 B_n^3$",
        fontsize=9.2,
    )
    eq4 = eq_svg_data_uri(
        r"$R_{u,k}^{\mathrm{LiFi}} = \frac{B_{\mathrm{VLC}}}{2} \log_2\left(1 + \frac{e}{2\pi} \cdot \frac{(\kappa R_{\mathrm{pd}} P_k H^{\mathrm{LOS}}_{u,k})^2}{\mathrm{ICI}_{u,k} + \sigma_{\mathrm{VLC},u,k}^2}\right)$",
        fontsize=9.0,
    )
    eq5 = eq_svg_data_uri(
        r"$\Pr(B_{t,u,a}=1 \mid B_{t-1,u,a}) = \alpha B_{t-1,u,a} + (1-\alpha) P^{\mathrm{phys}}_{t,u,a},\ \ \alpha = 0.72$",
        fontsize=9.0,
    )
    eq6 = eq_svg_data_uri(
        "$E(\\mathbf{x}) = -\\sum_{u,a} \\tilde{W}_{u,a} x_{u,a} + \\lambda_h \\sum_{u, a \\neq a^{\\mathrm{prev}}_u} x_{u,a}$\n"
        "$\\quad + \\sum_{a} \\mu_a \\left(\\sum_u x_{u,a}\\right)^2 + P_{\\mathrm{pen}} \\sum_u \\left(\\sum_a x_{u,a} - 1\\right)^2$",
        fontsize=9.0,
    )
    eq7 = eq_svg_data_uri(
        r"$P_{\mathrm{pen}} \geq 1.25\,\max\{\max \tilde{W},\ \lambda_h + \max_a \mu_a (2U - 1),\ 1\}$",
        fontsize=9.0,
    )
    eq8 = eq_svg_data_uri(
        "$\\max_{\\tau, e, s \\geq 0}\\ \\sum_{u} \\log(R_u(\\tau_u, e_u) + \\epsilon) - 25 \\sum_{u} s_u$\n"
        "$\\mathrm{s.t.}\\ \\sum_{u \\in \\mathcal{U}_a} \\tau_u \\leq 1,\\ \\sum_{u \\in \\mathcal{U}_a} e_u \\leq P_{\\max,a},\\ e_u \\leq P_{\\mathrm{peak},a}\\tau_u,\\ R_u+s_u \\geq R_{\\min}$",
        fontsize=8.6,
    )

    figs = {
        "f1": img_data_uri("fig_01_main_comparison.png"),
        "f2": img_data_uri("fig_02_tradeoff_pareto.png"),
        "f3": img_data_uri("fig_03_lambda_h_pareto.png"),
        "f4": img_data_uri("fig_04_predictor_evaluation.png"),
        "f6": img_data_uri("fig_06_scalability.png"),
        "f7": img_data_uri("fig_07_sensitivity_sweeps.png"),
        "f8": img_data_uri("fig_08_qaoa_study.png"),
        "f9": img_data_uri("fig_09_qualitative_timeseries.png"),
        "f10": img_data_uri("fig_10_handover_latency.png"),
    }

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>QLIWI: Hybrid Classical-Quantum Intelligent Optimization for Reliable LiFi/WiFi Networks</title>
<style>
  @page {{
    size: letter;
    margin: 0.62in 0.58in 0.68in 0.58in;
  }}
  * {{
    box-sizing: border-box;
  }}
  body {{
    font-family: "Times New Roman", Times, Georgia, serif;
    font-size: 9.4pt;
    line-height: 1.24;
    color: #000000;
    margin: 0;
    padding: 0;
  }}
  .two-col {{
    column-count: 2;
    column-gap: 0.22in;
    text-align: justify;
    hyphens: auto;
  }}
  .title-block {{
    column-span: all;
    text-align: center;
    margin-bottom: 12pt;
    padding-bottom: 4pt;
  }}
  h1.paper-title {{
    font-size: 19pt;
    font-weight: normal;
    line-height: 1.15;
    margin: 0 0 8pt 0;
    letter-spacing: -0.1px;
  }}
  .author {{
    font-size: 10.5pt;
    margin: 0 0 2pt 0;
  }}
  .affil {{
    font-size: 9pt;
    font-style: italic;
    margin: 0;
    color: #222;
  }}
  .abstract {{
    font-size: 8.8pt;
    line-height: 1.22;
    margin-bottom: 6pt;
    text-align: justify;
  }}
  .abstract strong {{
    font-style: italic;
  }}
  .keywords {{
    font-size: 8.8pt;
    line-height: 1.2;
    margin-bottom: 10pt;
    text-align: justify;
  }}
  .keywords strong {{
    font-style: italic;
  }}
  h2.sec {{
    font-size: 9.8pt;
    font-weight: normal;
    text-align: center;
    text-transform: uppercase;
    font-variant: small-caps;
    letter-spacing: 0.4px;
    margin: 10pt 0 4pt 0;
    break-after: avoid;
  }}
  h3.subsec {{
    font-size: 9.4pt;
    font-weight: normal;
    font-style: italic;
    margin: 6pt 0 3pt 0;
    text-align: left;
    break-after: avoid;
  }}
  p {{
    margin: 0 0 5pt 0;
    text-indent: 1em;
  }}
  p.noindent {{
    text-indent: 0;
  }}
  ol, ul {{
    margin: 2pt 0 6pt 0;
    padding-left: 14pt;
  }}
  li {{
    margin-bottom: 3pt;
  }}
  code, tt {{
    font-family: "Consolas", "Courier New", monospace;
    font-size: 8.2pt;
  }}
  .eq-row {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin: 4pt 0 5pt 0;
    break-inside: avoid;
  }}
  .eq-img {{
    flex: 1 1 auto;
    text-align: center;
    overflow: hidden;
  }}
  .eq-img img {{
    max-width: 96%;
    height: auto;
    max-height: 36pt;
  }}
  .eq-num {{
    flex: 0 0 auto;
    font-size: 9pt;
    padding-left: 4pt;
  }}
  .table-wrap, .fig-wrap {{
    break-inside: avoid;
    margin: 7pt 0 8pt 0;
    text-align: center;
  }}
  .span-all {{
    column-span: all;
    margin: 8pt 0 9pt 0;
    break-inside: avoid;
  }}
  .caption {{
    font-size: 8pt;
    line-height: 1.18;
    margin-bottom: 4pt;
    text-align: center;
  }}
  .fig-caption {{
    font-size: 8pt;
    line-height: 1.18;
    margin-top: 3pt;
    text-align: left;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 7.3pt;
    line-height: 1.15;
    margin: 0 auto;
  }}
  table.wide-tbl {{
    font-size: 7.8pt;
  }}
  th, td {{
    padding: 2.2pt 2.5pt;
    text-align: center;
  }}
  th:first-child, td:first-child {{
    text-align: left;
  }}
  thead tr {{
    border-top: 1.1pt solid #000;
    border-bottom: 0.7pt solid #000;
  }}
  tbody tr:last-child {{
    border-bottom: 1.1pt solid #000;
  }}
  tr.sep-top {{
    border-top: 0.5pt solid #888;
  }}
  tr.hl-row {{
    background-color: #f3f6fb;
    font-weight: bold;
  }}
  .fig-wrap img {{
    width: 100%;
    height: auto;
    display: block;
    margin: 0 auto;
  }}
  .refs {{
    font-size: 8pt;
    line-height: 1.18;
    text-align: left;
  }}
  .refs p {{
    text-indent: -14pt;
    padding-left: 14pt;
    margin-bottom: 3pt;
    break-inside: avoid;
  }}
</style>
</head>
<body>
<div class="two-col">

  <div class="title-block">
    <h1 class="paper-title">QLIWI: Hybrid Classical&ndash;Quantum Intelligent Optimization for Reliable LiFi/WiFi Networks</h1>
    <div class="author">Tejas Vilas</div>
    <div class="affil">QLIWI Open-Source Research Framework &bull; https://github.com/TejasTechluxverse7/QLIWI</div>
  </div>

  <div class="abstract">
    <strong>Abstract&mdash;</strong>Indoor hybrid Light-Fidelity (Li-Fi) and Wi-Fi networks combine high optical visible-light communication (VLC) capacity with omnidirectional RF coverage, yet suffer frequent link occlusions, random device-tilt fades, and vertical handover ping-pong. We present <strong>QLIWI</strong>, an open-source, reproducible optimization framework integrating (i) a 3D Lambertian VLC channel with shot, thermal, ambient noise, and co-channel interference alongside an indoor IEEE&nbsp;802.11ax 5&nbsp;GHz Wi-Fi model under Random Waypoint (RWP) mobility; (ii) causal PyTorch Long Short-Term Memory (LSTM) blockage prediction evaluated under strict episode-level splits; (iii) a reliability-weighted Quadratic Unconstrained Binary Optimization (QUBO) formulation with provable one-hot feasibility bounds and spatial room-zone decomposition; and (iv) post-association <tt>CVXPY</tt> proportional-fair airtime and power refinement. Across 20 paired seeds (<i>U</i> = 8 users, <i>T</i> = 20 slots), zone-decomposed QLIWI achieves 643.48 &plusmn; 42.01&nbsp;Mbps sum throughput and reduces user-level outage probability by 51.3% compared with strongest-signal association (0.0291 &plusmn; 0.0086 vs. 0.0597 &plusmn; 0.0209) while attaining +0.004% QUBO optimality gap vs. an exact <i>O</i>(<i>UA</i>) OR-Tools CP-SAT solver with 0.0 constraint violations. Paired ablations show that removing causal LSTM forecasting increases outage by +104.3% (<i>p</i> = 7.629&times;10<sup>&minus;6</sup>), while removing the handover penalty &lambda;<sub><i>h</i></sub> triples ping-pong (+200.0%, <i>p</i> = 1.526&times;10<sup>&minus;5</sup>). We also benchmark Quantum Approximate Optimization Algorithm (QAOA) circuits (<i>p</i> = 1&ndash;3, &le;15 qubits) on Qiskit Aer under depolarizing and readout noise, finding that warm-starting improves 9-qubit ideal <i>P</i>(opt) from 0.017 (<i>p</i> = 1 cold) to 0.266 (<i>p</i> = 3 warm), while explicitly noting that classical exact ILP and Simulated Annealing remain faster and no quantum speedup is claimed.
  </div>

  <div class="keywords">
    <strong>Index Terms&mdash;</strong>Li-Fi, VLC, hybrid Li-Fi/Wi-Fi, QUBO, QAOA, LSTM blockage prediction, convex optimization, proportional fairness, handover management.
  </div>

  <h2 class="sec">I. Introduction</h2>
  <p class="noindent">Dense indoor Light-Fidelity (Li-Fi) attocells unlock license-free optical bandwidth capable of hundreds of megabits per second per ceiling LED luminaire&nbsp;[1],&nbsp;[2]. However, unlike 5&nbsp;GHz RF Wi-Fi, optical wireless links depend strongly on line-of-sight (LOS) propagation, narrow receiver fields of view (FOV), user-held device orientation dynamics&nbsp;[3], co-channel inter-cell interference (ICI), and transient human-body occlusions. Consequently, naive strongest-signal user-to-access-point (AP) association exhibits frequent vertical handovers between Li-Fi and Wi-Fi tiers, ping-pong oscillations, and sharp quality-of-service (QoS) outages&nbsp;[4],&nbsp;[5].</p>
  <p>Bridging these tiers requires joint spatial-temporal intelligence: forecasting imminent optical blockages causally from motion and link histories, selecting balanced multi-user AP associations that avoid transient switching, and allocating AP airtime and transmit power under QoS constraints&nbsp;[6]. Discrete multi-user AP association maps naturally to Quadratic Unconstrained Binary Optimization (QUBO) and Ising Hamiltonians&nbsp;[7], inviting both scalable classical heuristics and exploratory benchmarking of near-term Quantum Approximate Optimization Algorithm (QAOA) ansatzes&nbsp;[8],&nbsp;[9].</p>
  <p>Existing prototype studies frequently suffer from three methodological gaps: (1)&nbsp;simplified channel abstractions omitting random receiver tilt, physical noise variances, and ICI; (2)&nbsp;unvalidated heuristic baselines (e.g., unconstrained swarm updates collapsing onto greedy seeds or blocked-link-agnostic resource splits); and (3)&nbsp;selective quantum reporting that logs only the best sampled bitstring rather than full sampling probabilities and noise sensitivity. In this work, we upgrade a starter QUBO prototype (<tt>qliwi.py</tt>) into <strong>QLIWI</strong>, a validated IEEE-grade Python benchmark suite addressing all three gaps.</p>
  <p>Our main contributions are as follows:</p>
  <ol>
    <li><strong>Physically Grounded Simulation &amp; Causal Forecasting:</strong> Integrates 3D Lambertian VLC physics&nbsp;[1],&nbsp;[10], AR(1) receiver tilt&nbsp;[3], RWP mobility, Markov Gilbert&ndash;Elliott occlusions, and a causal 19-feature PyTorch LSTM&nbsp;[11] compared against Logistic Regression and Persistence using strict episode-level splits.</li>
    <li><strong>Constrained QUBO, Exact ILP &amp; Decomposition:</strong> Validates the symmetric QUBO objective with a theoretical feasibility bound <i>P</i><sub>pen</sub>, adds spatial quadrant decomposition with border re-optimization, fixes PSO via discrete softmax exploration, adds a 3GPP-style RSS/SINR hysteresis + Time-to-Trigger (TTT) baseline, and introduces an exact <i>O</i>(<i>UA</i>) OR-Tools CP-SAT unary reformulation solving 200-qubit instances in &lt;80&nbsp;ms.</li>
    <li><strong>Convex Refinement &amp; Validated Fallbacks:</strong> Post-association <tt>CVXPY</tt> perspective optimization maximizes proportional fairness &Sigma;<sub><i>u</i></sub> log(<i>R<sub>u</sub></i> + &epsilon;) under AP power, airtime, and QoS constraints, contrasted against unblocked equal-share allocation and legacy blocked-link-agnostic naive allocation.</li>
    <li><strong>Rigorous 20-Seed &amp; Noisy QAOA Evaluation:</strong> Reports paired mean &plusmn; 95% Student-<i>t</i> CI, Wilcoxon signed-rank tests, environmental sweeps, scaling to <i>U</i> = 40 (200 qubits), and Qiskit Aer QAOA distribution metrics without claiming quantum speedup.</li>
  </ol>

  <h2 class="sec">II. System, Channel, and Mobility Models</h2>

  <h3 class="subsec">A. Indoor Geometry and Hybrid Topology</h3>
  <p class="noindent">We model an <i>L</i> &times; <i>L</i> indoor room (<i>L</i> = 8.0&nbsp;m) with ceiling-to-UE separation <i>H</i> = 2.5&nbsp;m. By default, a 2 &times; 2 grid of <i>K</i> = 4 ceiling LED APs sits at (2,2), (2,6), (6,2), and (6,6)&nbsp;m alongside a centered IEEE~802.11ax 5&nbsp;GHz Wi-Fi AP at (4,4)&nbsp;m (<i>A</i> = <i>K</i> + 1 = 5 APs; swept across <i>A</i> &isin; {{5, 10, 17}}). Time advances in discrete slots &Delta;<i>t</i> = 0.5&nbsp;s.</p>

  <h3 class="subsec">B. 3D Lambertian VLC Channel Model</h3>
  <p class="noindent">For user <i>u</i> at (<i>x<sub>u</sub></i>, <i>y<sub>u</sub></i>) and LED <i>k</i> at (<i>x<sub>k</sub></i>, <i>y<sub>k</sub></i>), slant distance is <i>d<sub>u,k</sub></i> = [(<i>x<sub>u</sub></i>&minus;<i>x<sub>k</sub></i>)<sup>2</sup> + (<i>y<sub>u</sub></i>&minus;<i>y<sub>k</sub></i>)<sup>2</sup> + <i>H</i><sup>2</sup>]<sup>1/2</sup> and downward irradiance cosine is cos&nbsp;&phi;<sub><i>u,k</i></sub> = <i>H</i>/<i>d<sub>u,k</sub></i>. Device orientation follows an AR(1) process (&rho; = 0.85) on polar tilt &theta;<sub><i>u</i></sub> (mean 20&deg;, std 10&deg;, capped at 60&deg;) and smoothed heading azimuth &omega;<sub><i>u</i></sub>&nbsp;[3], defining normal <b>n</b><sub><i>u</i></sub> = (sin&theta;<sub><i>u</i></sub>cos&omega;<sub><i>u</i></sub>, sin&theta;<sub><i>u</i></sub>sin&omega;<sub><i>u</i></sub>, cos&theta;<sub><i>u</i></sub>) and incidence cosine cos&nbsp;&psi;<sub><i>u,k</i></sub>. The optical LOS DC gain is&nbsp;[1]:</p>
  <div class="eq-row">
    <div class="eq-img"><img src="{eq1}" alt="Eq 1"></div>
    <div class="eq-num">(1)</div>
  </div>
  <p class="noindent">where <i>m</i> = &minus;ln2/ln(cos&Phi;<sub>1/2</sub>) = 1.0 (&Phi;<sub>1/2</sub> = 60&deg;), <i>A</i><sub>pd</sub> = 10<sup>&minus;4</sup>&nbsp;m<sup>2</sup>, <i>T<sub>s</sub></i> = 1.0, &Psi;<sub><i>c</i></sub> = 60&deg;, and concentrator gain <i>g</i>(&psi;) = <i>n<sub>c</sub></i><sup>2</sup>/sin<sup>2</sup>&Psi;<sub><i>c</i></sub> (<i>n<sub>c</sub></i> = 1.5). With <i>P<sub>k</sub></i> = 10&nbsp;W, <i>R</i><sub>pd</sub> = 0.53&nbsp;A/W, and DCO-OFDM scale &kappa; = 0.5, desired electrical power is <i>S<sub>u,k</sub></i> = (&kappa;<i>R</i><sub>pd</sub><i>P<sub>k</sub>H<sub>u,k</sub></i>)<sup>2</sup> and full co-channel interference is ICI<sub><i>u,k</i></sub> = &Sigma;<sub><i>j&ne;k</i></sub> <i>S<sub>u,j</sub></i>. Over effective bandwidth <i>B<sub>n</sub></i> = 0.5<i>B</i><sub>VLC</sub> = 20&nbsp;MHz, shot noise (from total optical power and ambient current <i>I</i><sub>bg</sub> = 740&nbsp;&mu;A) and FET thermal noise follow&nbsp;[1]:</p>
  <div class="eq-row">
    <div class="eq-img"><img src="{eq2}" alt="Eq 2"></div>
    <div class="eq-num">(2)</div>
  </div>
  <div class="eq-row">
    <div class="eq-img"><img src="{eq3}" alt="Eq 3"></div>
    <div class="eq-num">(3)</div>
  </div>
  <p class="noindent">Applying noise multiplier &eta;<sub>noise</sub> gives &sigma;<sup>2</sup><sub>VLC,<i>u,k</i></sub> = &eta;<sub>noise</sub>(&sigma;<sup>2</sup><sub>shot,<i>u,k</i></sub> + &sigma;<sup>2</sup><sub>th</sub>), yielding DCO-OFDM capacity&nbsp;[10]:</p>
  <div class="eq-row">
    <div class="eq-img"><img src="{eq4}" alt="Eq 4"></div>
    <div class="eq-num">(4)</div>
  </div>

  <h3 class="subsec">C. IEEE 802.11ax Wi-Fi Model and Markov Blockage</h3>
  <p class="noindent">The 5&nbsp;GHz Wi-Fi AP (<i>P</i><sub>WiFi</sub> = 20&nbsp;dBm, <i>B</i><sub>WiFi</sub> = 40&nbsp;MHz, noise figure 7&nbsp;dB) uses an indoor TGax breakpoint path-loss slope (<i>d</i><sub>bp</sub> = 5.0&nbsp;m) with AR(1)-correlated log-normal shadowing (&sigma;<sub>sh</sub> = 2.0&nbsp;dB), MAC efficiency &eta;<sub>MAC</sub> = 0.55, and 200.0&nbsp;Mbps rate cap. Optical occlusion probability rises with crowd density &rho;<sub><i>c</i></sub>, distance, and tilt (and equals 0.99 outside FOV), while Wi-Fi has deep-fade rate 0.01&rho;<sub><i>c</i></sub>. Binary blockages <i>B<sub>t,u,a</sub></i> evolve via a Gilbert&ndash;Elliott chain:</p>
  <div class="eq-row">
    <div class="eq-img"><img src="{eq5}" alt="Eq 5"></div>
    <div class="eq-num">(5)</div>
  </div>
  <p>We strictly distinguish <strong>link-level blockage rate</strong> (fraction of all (<i>t,u,a</i>) links with <i>B<sub>t,u,a</sub></i> = 1) from <strong>user-level outage probability</strong> (fraction of (<i>t,u</i>) user-slots whose realized serving throughput falls below <i>R</i><sub>min</sub> = 2.0&nbsp;Mbps).</p>

  <div class="table-wrap">
    <div class="caption">TABLE I<br>Key System &amp; Benchmark Parameters (<tt>config_dump.json</tt>)</div>
    <table>
      <thead><tr><th>Parameter</th><th>Verified Value</th></tr></thead>
      <tbody>
        <tr><td>Room &amp; ceiling (<i>L</i>, <i>H</i>)</td><td>8.0&nbsp;m &times; 8.0&nbsp;m, <i>H</i> = 2.5&nbsp;m</td></tr>
        <tr><td>AP topology</td><td>4 LEDs (10&nbsp;W) + 1 Wi-Fi (20&nbsp;dBm)</td></tr>
        <tr><td>VLC optics</td><td>&Phi;<sub>1/2</sub>=60&deg;, &Psi;<sub><i>c</i></sub>=60&deg;, <i>A</i><sub>pd</sub>=10<sup>&minus;4</sup>&nbsp;m<sup>2</sup>, <i>R</i><sub>pd</sub>=0.53&nbsp;A/W, <i>n<sub>c</sub></i>=1.5</td></tr>
        <tr><td>VLC BW / ambient</td><td>40&nbsp;MHz (20&nbsp;MHz eff.), <i>I</i><sub>bg</sub>=740&nbsp;&mu;A</td></tr>
        <tr><td>Wi-Fi TGax</td><td>5&nbsp;GHz, 40&nbsp;MHz, NF=7&nbsp;dB, &eta;<sub>MAC</sub>=0.55, cap 200&nbsp;Mbps</td></tr>
        <tr><td>RWP mobility</td><td><i>U</i>=8, <i>T</i>=20 slots, &Delta;<i>t</i>=0.5&nbsp;s, 0.4&ndash;1.6&nbsp;m/s</td></tr>
        <tr><td>QUBO weights</td><td>&lambda;<sub><i>h</i></sub>=0.3, <i>P</i><sub>pen</sub>=3.0, &mu;<sub>LiFi</sub>=0.08, &mu;<sub>WiFi</sub>=0.02, 120 sweeps</td></tr>
        <tr><td>LSTM predictor</td><td>12/4/4 ep. split (<tt>2000..2019</tt>), <i>k</i>=6, 16 epochs</td></tr>
        <tr><td>Refinement budgets</td><td><i>R</i><sub>min</sub>=2.0&nbsp;Mbps, <i>P</i><sub>max</sub><sup>LiFi</sup>=12&nbsp;W, <i>P</i><sub>min</sub>=1&nbsp;W, <i>P</i><sub>WiFi</sub>=0.1&nbsp;W</td></tr>
        <tr><td>HO interruption</td><td>VHO: 50.0&nbsp;ms, HHO: 15.0&nbsp;ms</td></tr>
        <tr><td>Seeds &amp; QAOA</td><td>20 paired seeds (<tt>100..119</tt>), 1024 shots</td></tr>
      </tbody>
    </table>
  </div>

  <h2 class="sec">III. Causal Blockage Prediction</h2>
  <p class="noindent">Predictors consume strictly causal <i>k</i>-slot windows {{<i>t&minus;k</i>, &hellip;, <i>t&minus;1</i>}} of 19 engineered features per (<i>u,a</i>) pair: normalized position, velocity, speed, tilt, azimuth harmonics, UE-to-AP offset, distance, radial velocity toward AP, log-gain, normalized SINR, normalized rate, lagged blockage flag <i>B<sub>t&minus;1,u,a</sub></i>, current serving indicator, handover flag, and AP tier. Across 20 generated episodes (<tt>2000..2019</tt>), an episode-level 12/4/4 train/validation/test partition leaves 2,240 held-out test samples. We compare: (1)&nbsp;<tt>BlockageLSTM</tt> (2-layer PyTorch LSTM, hidden size 32, dropout 0.15, <tt>LayerNorm</tt>, MLP head, AdamW); (2)&nbsp;<tt>LogisticBlockagePredictor</tt> (standardized &ell;<sub>2</sub> logistic regression); and (3)&nbsp;<tt>PersistencePredictor</tt> (0.99<i>B<sub>t&minus;1,u,a</sub></i> + 0.01(1&minus;<i>B<sub>t&minus;1,u,a</sub></i>)).</p>

  <h2 class="sec">IV. QUBO Formulation, Decomposition &amp; Solvers</h2>

  <h3 class="subsec">A. Symmetrized QUBO and Feasibility Bound</h3>
  <p class="noindent">Let <i>W<sub>u,a</sub></i> = <i>R<sub>u,a</sub></i>(1 &minus; <i>P̂<sub>B,u,a</sub></i>) and normalize <i>W̃<sub>u,a</sub></i> = <i>W<sub>u,a</sub></i>/(max <i>W</i> + &epsilon;). Flattening binary association variables <i>x<sub>u,a</sub></i> &isin; {{0, 1}} at index <i>i</i> = <i>uA</i> + <i>a</i>, the QUBO cost minimized as <i>E</i>(<b>x</b>) = <b>x</b><sup>T</sup><i>Q</i><b>x</b> is&nbsp;[7]:</p>
  <div class="eq-row">
    <div class="eq-img"><img src="{eq6}" alt="Eq 6"></div>
    <div class="eq-num">(6)</div>
  </div>
  <p class="noindent">up to constant offset <i>UP</i><sub>pen</sub>. Setting</p>
  <div class="eq-row">
    <div class="eq-img"><img src="{eq7}" alt="Eq 7"></div>
    <div class="eq-num">(7)</div>
  </div>
  <p class="noindent">guarantees that every infeasible assignment has strictly higher energy than an adjacent one-hot vector, preventing constraint violations as <i>U</i> scales to 40 (200 qubits).</p>

  <h3 class="subsec">B. Room-Zone Decomposition &amp; Solvers Suite</h3>
  <p class="noindent">Spatial decomposition partitions the room into 2&times;2 quadrants. Using exact binary idempotence (<i>x<sub>i</sub></i><sup>2</sup> = <i>x<sub>i</sub></i>), fixing complement variables <b>x</b><sub><i>S<sup>c</sup></i></sub> shifts the sub-QUBO diagonal by +2(<i>Q<sub>S,S<sup>c</sup></sub></i><b>x</b><sub><i>S<sup>c</sup></i></sub>). Phase&nbsp;1 solves each quadrant sequentially; Phase&nbsp;2 re-optimizes border users within 1.0&nbsp;m of internal boundaries. We benchmark 11 methods: <tt>Strongest</tt>, <tt>Hysteresis HO</tt> (RSS/SINR margin 0&ndash;6&nbsp;dB, default 3&nbsp;dB, TTT=2), <tt>Reliability Greedy</tt>, <tt>OR-Tools ILP</tt> (exact <i>O</i>(<i>UA</i>) unary cardinality reformulation <i>n<sub>a</sub></i><sup>2</sup> = &Sigma;<sub><i>k</i></sub>(2<i>k</i>&minus;1)<i>y<sub>a,k</sub></i>), <tt>Full SA</tt>, <tt>QLIWI (Decomp SA)</tt>, <tt>PSO (Random Init)</tt> (discrete softmax categorical swarm without greedy collapse), <tt>GA</tt>, <tt>PPO</tt>/<tt>DQN</tt> (trained 120 episodes), and <tt>Ocean SA sampler (classical)</tt> (<tt>dwave-samplers</tt>). Native Qiskit QAOA circuits&nbsp;[8] (<i>p</i> = 1&ndash;3, COBYLA, 1024 shots, cold vs. warm-start&nbsp;[9]) are evaluated on Aer statevector and density-matrix/readout noise models.</p>

  <h2 class="sec">V. Convex Post-Association Refinement</h2>
  <p class="noindent">Given assignment <i>a</i>(<i>u</i>) and active unblocked users <i>U<sub>a</sub></i>, <tt>refine_resources_cvxpy</tt> solves per AP using <tt>CVXPY</tt> (<tt>CLARABEL</tt>/<tt>SCS</tt>) via concave perspective utility &minus;<tt>rel_entr</tt>(&tau;<sub><i>u</i></sub>, &tau;<sub><i>u</i></sub> + &alpha;<sub><i>u</i></sub><i>e<sub>u</sub></i>)&nbsp;[6]:</p>
  <div class="eq-row">
    <div class="eq-img"><img src="{eq8}" alt="Eq 8"></div>
    <div class="eq-num">(8)</div>
  </div>
  <p class="noindent">with realized TDMA rate <i>R<sub>u</sub></i> = &tau;<sub><i>u</i></sub><i>B</i><sub>eff,<i>u</i></sub>log<sub>2</sub>(1 + &alpha;<sub><i>u</i></sub><i>e<sub>u</sub></i>/&tau;<sub><i>u</i></sub>). We compare against unblocked <tt>equal_share_allocation</tt> and legacy blocked-link-agnostic <tt>naive_allocation</tt>.</p>

  <div class="table-wrap span-all">
    <div class="caption">TABLE II<br>Main 11-Method Benchmark Comparison Across 20 Paired Seeds (<i>U</i> = 8, <i>T</i> = 20, Mean &plusmn; 95% CI, Zero Violations for All)</div>
    <table class="wide-tbl">
      <thead>
        <tr>
          <th>Method</th><th>Sum Tput (Mbps)</th><th>User Outage</th><th>Handover Rate</th><th>Ping-Pong</th><th>Jain</th><th>Time/Slot (ms)</th><th>Gap vs ILP (%)</th>
        </tr>
      </thead>
      <tbody>
        <tr class="hl-row"><td>QLIWI (Decomp SA)</td><td>643.48 &plusmn; 42.01</td><td>0.0291 &plusmn; 0.0086</td><td>0.0809 &plusmn; 0.0114</td><td>0.0066 &plusmn; 0.0025</td><td>0.767 &plusmn; 0.050</td><td>52.27 &plusmn; 7.16</td><td>+0.004</td></tr>
        <tr><td>OR-Tools ILP</td><td>643.27 &plusmn; 42.25</td><td>0.0291 &plusmn; 0.0086</td><td>0.0803 &plusmn; 0.0113</td><td>0.0063 &plusmn; 0.0023</td><td>0.766 &plusmn; 0.050</td><td>15.47 &plusmn; 1.42</td><td>0.000</td></tr>
        <tr><td>Full SA</td><td>643.27 &plusmn; 42.25</td><td>0.0291 &plusmn; 0.0086</td><td>0.0803 &plusmn; 0.0113</td><td>0.0063 &plusmn; 0.0023</td><td>0.766 &plusmn; 0.050</td><td>23.79 &plusmn; 3.21</td><td>0.000</td></tr>
        <tr><td>PSO (Random Init)</td><td>643.81 &plusmn; 42.52</td><td>0.0294 &plusmn; 0.0087</td><td>0.0809 &plusmn; 0.0114</td><td>0.0063 &plusmn; 0.0023</td><td>0.768 &plusmn; 0.050</td><td>17.26 &plusmn; 2.00</td><td>+0.006</td></tr>
        <tr><td>GA</td><td>643.50 &plusmn; 42.29</td><td>0.0291 &plusmn; 0.0086</td><td>0.0809 &plusmn; 0.0112</td><td>0.0069 &plusmn; 0.0028</td><td>0.766 &plusmn; 0.050</td><td>98.49 &plusmn; 13.65</td><td>&minus;0.002</td></tr>
        <tr><td>Strongest</td><td>644.45 &plusmn; 42.21</td><td>0.0597 &plusmn; 0.0209</td><td>0.1089 &plusmn; 0.0141</td><td>0.0163 &plusmn; 0.0053</td><td>0.782 &plusmn; 0.047</td><td>0.039 &plusmn; 0.004</td><td>+0.323</td></tr>
        <tr><td>Reliability Greedy</td><td>626.85 &plusmn; 41.53</td><td>0.0225 &plusmn; 0.0069</td><td>0.1030 &plusmn; 0.0147</td><td>0.0198 &plusmn; 0.0062</td><td>0.773 &plusmn; 0.049</td><td>0.048 &plusmn; 0.006</td><td>&minus;0.118</td></tr>
        <tr><td>Hysteresis HO (3 dB)</td><td>261.45 &plusmn; 35.20</td><td>0.0203 &plusmn; 0.0076</td><td>0.0109 &plusmn; 0.0048</td><td>0.0000 &plusmn; 0.0000</td><td>0.854 &plusmn; 0.061</td><td>0.053 &plusmn; 0.006</td><td>+1.584</td></tr>
        <tr><td>PPO (120 eps)</td><td>200.00 &plusmn; 0.00</td><td>0.0159 &plusmn; 0.0068</td><td>0.0000 &plusmn; 0.0000</td><td>0.0000 &plusmn; 0.0000</td><td>0.996 &plusmn; 0.002</td><td>2.26 &plusmn; 0.29</td><td>+1.833</td></tr>
        <tr><td>DQN (120 eps)</td><td>535.06 &plusmn; 41.69</td><td>0.0269 &plusmn; 0.0075</td><td>0.0632 &plusmn; 0.0092</td><td>0.0063 &plusmn; 0.0035</td><td>0.724 &plusmn; 0.047</td><td>2.00 &plusmn; 0.29</td><td>+0.341</td></tr>
        <tr><td>Ocean SA sampler (classical)</td><td>629.11 &plusmn; 42.70</td><td>0.0394 &plusmn; 0.0099</td><td>0.1059 &plusmn; 0.0102</td><td>0.0122 &plusmn; 0.0033</td><td>0.769 &plusmn; 0.045</td><td>102.59 &plusmn; 8.24</td><td>+0.489</td></tr>
      </tbody>
    </table>
  </div>

  <div class="fig-wrap span-all">
    <img src="{figs['f1']}" alt="Main comparison">
    <div class="fig-caption">Fig. 1. Main 11-method baseline comparison across 20 paired seeds (<i>U</i> = 8, <i>T</i> = 20, mean &plusmn; 95% CI). All solvers satisfy exact one-hot constraints (0.0 violations).</div>
  </div>

  <h2 class="sec">VI. Results &amp; Statistical Analysis</h2>

  <h3 class="subsec">A. Main Baseline Comparison &amp; Pareto Trade-Offs</h3>
  <p class="noindent">As detailed in Table&nbsp;II and Fig.&nbsp;1, <tt>QLIWI (Decomp SA)</tt> sustains 643.48 &plusmn; 42.01&nbsp;Mbps (within 0.15% of <tt>Strongest</tt>) while cutting user outage by 51.3% (0.0291 vs. 0.0597), handover rate by 25.7%, ping-pong by 59.6%, and episode interruption latency from 825.8&nbsp;ms to 615.0&nbsp;ms (Fig.&nbsp;8). Randomly initialized <tt>PSO</tt> matches <tt>ILP</tt> within +0.006% QUBO gap without greedy initialization. Conversely, <tt>Reliability Greedy</tt> achieves lower outage (0.0225) at lower throughput (626.85&nbsp;Mbps) and 3.0&times; more ping-pong (0.0198); <tt>Hysteresis HO</tt> (3&nbsp;dB) cuts handovers to 0.0109 at the expense of Wi-Fi lock-in (261.45&nbsp;Mbps); and <tt>PPO</tt> (120 eps) collapses conservatively onto all-Wi-Fi association (200.00&nbsp;Mbps, 0.0 HO).</p>
  <p>Figs.&nbsp;2 and 3 illustrate 2D Pareto frontiers and the &lambda;<sub><i>h</i></sub> sensitivity sweep. Setting &lambda;<sub><i>h</i></sub> = 0.3 reduces ping-pong from 0.0198 to 0.0066 while preserving peak throughput (~643.5&nbsp;Mbps); beyond 0.5, excessive switching aversion traps users on poor links (288.0&nbsp;Mbps at &lambda;<sub><i>h</i></sub> = 1.0).</p>

  <div class="fig-wrap">
    <img src="{figs['f2']}" alt="Tradeoff pareto">
    <div class="fig-caption">Fig. 2. Throughput vs. handover rate (left) and user outage vs. handover rate (right) with 95% CI error bars and Pareto fronts.</div>
  </div>

  <div class="fig-wrap">
    <img src="{figs['f3']}" alt="Lambda_h sweep">
    <div class="fig-caption">Fig. 3. Sweep of QUBO handover penalty &lambda;<sub><i>h</i></sub> &isin; [0, 1.0] across 20 paired seeds.</div>
  </div>

  <h3 class="subsec">B. Causal Predictors &amp; Paired Ablation Study</h3>
  <p class="noindent">Table&nbsp;III and Fig.&nbsp;4 compare predictors on the 4-episode test split and 20-seed closed-loop control. While <tt>LSTM</tt> attains the best ROC-AUC (0.9793) and Brier calibration (0.0523), hard {0,1} <tt>Persistence</tt> yields lower closed-loop outage (0.0197 vs. 0.0291) under sticky Markov occlusions, whereas soft-calibrated <tt>LSTM</tt> reduces handovers (0.0809 vs. 0.0891) and ping-pong (0.0066 vs. 0.0097).</p>
  <p>Table&nbsp;IV confirms each component via paired Wilcoxon tests: removing LSTM raises outage +104.3% (<i>p</i> = 7.6&times;10<sup>&minus;6</sup>, <i>d<sub>z</sub></i> = 1.11); dropping &lambda;<sub><i>h</i></sub> increases handover +29.3% and ping-pong +200.0% (<i>p</i> = 1.5&times;10<sup>&minus;5</sup>); and replacing CVXPY with <tt>naive allocation</tt> lowers throughput &minus;2.62% (<i>p</i> = 1.9&times;10<sup>&minus;6</sup>), whereas unblocked <tt>equal alloc</tt> matches CVXPY (+0.00%, <i>p</i> = 0.083) because Kelly proportional fairness&nbsp;[6] simplifies to equal TDMA when <i>R</i><sub>min</sub> = 2.0&nbsp;Mbps is slack.</p>

  <div class="table-wrap">
    <div class="caption">TABLE III<br>Held-Out Predictors (2,240 Samples) &amp; Closed-Loop QLIWI Outage</div>
    <table>
      <thead><tr><th>Predictor</th><th>AUC / Brier</th><th>F1</th><th>E2E Outage</th><th>HO / PP</th></tr></thead>
      <tbody>
        <tr><td>LSTM</td><td>0.9793 / 0.0523</td><td>0.9343</td><td>0.0291 &plusmn; 0.0086</td><td>0.0809 / 0.0066</td></tr>
        <tr><td>Logistic Reg.</td><td>0.9783 / 0.0538</td><td>0.9327</td><td>0.0256 &plusmn; 0.0074</td><td>0.0859 / 0.0090</td></tr>
        <tr><td>Persistence</td><td>0.9376 / 0.0621</td><td>0.9354</td><td>0.0197 &plusmn; 0.0057</td><td>0.0891 / 0.0097</td></tr>
        <tr><td>No Predictor</td><td>&mdash;</td><td>&mdash;</td><td>0.0594 &plusmn; 0.0177</td><td>0.0898 / 0.0066</td></tr>
        <tr><td>Oracle (True <i>B</i>)</td><td>1.0000 / 0.0000</td><td>1.0000</td><td>0.0044 &plusmn; 0.0040</td><td>0.0891 / 0.0076</td></tr>
      </tbody>
    </table>
  </div>

  <div class="fig-wrap">
    <img src="{figs['f4']}" alt="Predictor evaluation">
    <div class="fig-caption">Fig. 4. Held-out ROC (left), calibration diagram (center), and closed-loop QLIWI outage (right).</div>
  </div>

  <div class="table-wrap">
    <div class="caption">TABLE IV<br>Component Ablations Across 20 Paired Seeds (Wilcoxon <i>p</i>, Cohen's <i>d<sub>z</sub></i>)</div>
    <table>
      <thead><tr><th>Ablation</th><th>Tput &Delta;% (<i>p</i>)</th><th>Outage &Delta;% (<i>p</i>, <i>d<sub>z</sub></i>)</th><th>HO &Delta;% (<i>p</i>, <i>d<sub>z</sub></i>)</th></tr></thead>
      <tbody>
        <tr><td>QLIWI (Full)</td><td>643.48 Mbps</td><td>0.0291</td><td>0.0809</td></tr>
        <tr><td>w/o LSTM</td><td>+3.40% (8.2e&minus;5)</td><td>+104.3% (7.6e&minus;6, 1.11)</td><td>+11.0% (8.5e&minus;3, 0.65)</td></tr>
        <tr><td>w/o HO term</td><td>&minus;2.24% (4.2e&minus;3)</td><td>&minus;6.5% (0.470, &minus;0.21)</td><td>+29.3% (1.5e&minus;5, 1.50)</td></tr>
        <tr><td>w/o ref. (equal)</td><td>+0.00% (0.083)</td><td>0.0% (1.00)</td><td>0.0% (1.00)</td></tr>
        <tr><td>naive alloc.</td><td>&minus;2.62% (1.9e&minus;6)</td><td>0.0% (1.00)</td><td>0.0% (1.00)</td></tr>
        <tr><td>w/o decomp.</td><td>&minus;0.03% (1.00)</td><td>0.0% (1.00)</td><td>&minus;0.8% (1.00)</td></tr>
        <tr><td>w/o warm start</td><td>0.00% (1.00)</td><td>0.0% (1.00)</td><td>0.0% (1.00)</td></tr>
      </tbody>
    </table>
  </div>

  <h3 class="subsec">C. Scalability, Sensitivity &amp; Qualitative Trace</h3>
  <p class="noindent">Table&nbsp;V and Fig.&nbsp;5 evaluate scaling up to <i>U</i> = 40 (200 qubits). Owing to its <i>O</i>(<i>UA</i>) unary cardinality structure, <tt>OR-Tools ILP</tt> finishes in 78.35&nbsp;ms at <i>U</i> = 40, outpacing <tt>Full SA</tt> (105.56&nbsp;ms) and <tt>Decomposed SA</tt> (175.22&nbsp;ms, gap +0.058%). With fixed per-zone sweeps, decomposition shows no classical runtime crossover up to <i>U</i> = 40, serving primarily to bound QUBO sizes for variational quantum circuits while preserving feasibility (0.0 violations vs. <tt>GA</tt> +0.612% gap). Environmental sweeps (Fig.&nbsp;6) and the single-seed trace in Fig.&nbsp;7 further confirm stable handover suppression and reactive causal LSTM spikes on real optical occlusions (<tt>UE0-LiFi1</tt>).</p>

  <div class="table-wrap">
    <div class="caption">TABLE V<br>Scalability Across <i>U</i> = 4&ndash;40 (20&ndash;200 Qubits, 20 Seeds)</div>
    <table>
      <thead><tr><th><i>U</i> (Qubits)</th><th>Solver</th><th>ms</th><th>Tput</th><th>Outage</th><th>Gap (%)</th></tr></thead>
      <tbody>
        <tr><td>4 (20)</td><td>ILP / SA / Decomp</td><td>8.9 / 14.2 / 31.9</td><td>434.1 / 434.1 / 434.6</td><td>0.016 / 0.016 / 0.016</td><td>0.0 / 0.0 / &minus;0.01</td></tr>
        <tr class="sep-top"><td>20 (100)</td><td>ILP / SA / Decomp</td><td>38.8 / 54.8 / 103.9</td><td>950.7 / 950.3 / 949.3</td><td>0.041 / 0.042 / 0.041</td><td>0.0 / +0.00 / +0.02</td></tr>
        <tr class="sep-top"><td>40 (200)</td><td>ILP / SA / Decomp / GA</td><td>78.4 / 105.6 / 175.2 / 125.9</td><td>953.9 / 960.7 / 941.4 / 1036.4</td><td>0.069 / 0.070 / 0.085 / 0.103</td><td>0.0 / +0.01 / +0.06 / +0.61</td></tr>
      </tbody>
    </table>
  </div>

  <div class="fig-wrap">
    <img src="{figs['f6']}" alt="Scalability">
    <div class="fig-caption">Fig. 5. Scalability from <i>U</i> = 4 to <i>U</i> = 40 (20&ndash;200 qubits): runtime (log scale), sum throughput, outage, and optimality gap.</div>
  </div>

  <div class="fig-wrap span-all">
    <img src="{figs['f7']}" alt="Sensitivity sweeps">
    <div class="fig-caption">Fig. 6. Four-panel environmental sensitivity sweeps (user speed, crowd density, AP count, receiver noise scale) across 20 seeds.</div>
  </div>

  <div class="fig-wrap span-all">
    <img src="{figs['f9']}" alt="Qualitative trace">
    <div class="fig-caption">Fig. 7. Qualitative time series (<tt>seed 100</tt>, <i>U</i> = 6): RWP map (left), AP association timeline showing ping-pong suppression (top-right), and optical blockage vs. causal LSTM response on <tt>UE0-LiFi1</tt> (bottom-right).</div>
  </div>

  <div class="fig-wrap">
    <img src="{figs['f10']}" alt="Handover latency">
    <div class="fig-caption">Fig. 8. Cumulative service interruption latency per episode (50&nbsp;ms vertical HO, 15&nbsp;ms horizontal HO) across all 11 methods.</div>
  </div>

  <h3 class="subsec">D. Qiskit Aer QAOA &amp; Noise Sensitivity</h3>
  <p class="noindent">Table&nbsp;VI and Fig.&nbsp;9 report complete sampling distributions on 9-qubit (<tt>U3_A3</tt>) and 15-qubit (<tt>U3_A5</tt>) QUBO instances. Warm-starting lifts 9-qubit ideal <i>P</i>(opt) from 0.017 (<i>p</i> = 1 cold, approx. ratio 0.757) to 0.266 (<i>p</i> = 3 warm, ratio 0.908) and reaches 0.205 at 15 qubits (ratio 0.887, circuit depth 50, 135 two-qubit gates). Gate depolarizing error (<i>p</i><sub>dep</sub> = 0.01) and readout error (<i>p</i><sub>ro</sub> = 0.02) halve warm-start <i>P</i>(opt) at <i>p</i> = 2 from 0.245 to 0.120.</p>

  <div class="table-wrap">
    <div class="caption">TABLE VI<br>Qiskit Aer QAOA Study (20 Seeds, 1024 Shots)</div>
    <table>
      <thead><tr><th>Inst. (<i>n</i>)</th><th><i>p</i> / Init</th><th>Noise</th><th><i>P</i>(opt)</th><th><i>P</i>(feas)</th><th>Ratio</th><th>Depth/2Q</th></tr></thead>
      <tbody>
        <tr><td>U3_A3 (9q)</td><td>1 / cold</td><td>ideal</td><td>0.017</td><td>0.390</td><td>0.757</td><td>14 / 18</td></tr>
        <tr><td>U3_A3 (9q)</td><td>3 / cold</td><td>ideal</td><td>0.069</td><td>0.523</td><td>0.881</td><td>30 / 54</td></tr>
        <tr><td>U3_A3 (9q)</td><td>1 / warm</td><td>ideal</td><td>0.198</td><td>0.542</td><td>0.894</td><td>16 / 18</td></tr>
        <tr><td>U3_A3 (9q)</td><td>2 / warm</td><td>ideal</td><td>0.245</td><td>0.492</td><td>0.897</td><td>25 / 36</td></tr>
        <tr><td>U3_A3 (9q)</td><td>2 / warm</td><td>0.01/0.02</td><td>0.120</td><td>0.328</td><td>0.867</td><td>25 / 36</td></tr>
        <tr><td>U3_A3 (9q)</td><td>3 / warm</td><td>ideal</td><td>0.266</td><td>0.464</td><td>0.908</td><td>36 / 54</td></tr>
        <tr><td>U3_A5 (15q)</td><td>3 / cold</td><td>ideal</td><td>0.022</td><td>0.241</td><td>0.860</td><td>44 / 135</td></tr>
        <tr><td>U3_A5 (15q)</td><td>3 / warm</td><td>ideal</td><td>0.205</td><td>0.297</td><td>0.887</td><td>50 / 135</td></tr>
      </tbody>
    </table>
  </div>

  <div class="fig-wrap">
    <img src="{figs['f8']}" alt="QAOA study">
    <div class="fig-caption">Fig. 9. Ideal QAOA <i>P</i>(opt) and expected-energy approximation ratio (top) alongside depolarizing noise heatmaps (bottom, <i>p</i><sub>ro</sub> = 0.01).</div>
  </div>

  <h2 class="sec">VII. Honest Limitations &amp; Conclusions</h2>
  <p class="noindent">All models run on synthetic RWP, Lambertian VLC, and Markov occlusion traces rather than physical Li-Fi hardware testbeds; QAOA experiments run solely on Qiskit Aer simulators (&le;15 qubits), while <tt>Ocean SA sampler (classical)</tt> executes classical SA. Exact classical <tt>OR-Tools ILP</tt> (78.35&nbsp;ms at <i>U</i> = 40) and <tt>Full SA</tt> (105.56&nbsp;ms) outperform simulated QAOA in both runtime and objective quality, and zone decomposition exhibits no classical runtime speedup up to <i>U</i> = 40 under fixed sweeps. Honest baseline trade-offs also persist: <tt>Reliability Greedy</tt> achieves lower outage (0.0225 vs. 0.0291), <tt>Persistence</tt> reduces closed-loop outage relative to <tt>LSTM</tt> (0.0197 vs. 0.0291), and <tt>PPO</tt> pins users onto Wi-Fi (200.00&nbsp;Mbps) under 120 training episodes. Across 18 verified unit and smoke tests (<tt>pytest</tt>), QLIWI offers a rigorous, fully reproducible foundation for reliable hybrid Li-Fi/Wi-Fi research.</p>

  <h2 class="sec">References</h2>
  <div class="refs">
    <p>[1] T. Komine and M. Nakagawa, &ldquo;Fundamental analysis for visible-light communication system using LED lights,&rdquo; <em>IEEE Trans. Consum. Electron.</em>, vol. 50, no. 1, pp. 100&ndash;107, Feb. 2004.</p>
    <p>[2] X. Wu, M. D. Soltani, L. Zhou, M. Safari, and H. Haas, &ldquo;Hybrid LiFi and WiFi networks: A survey,&rdquo; <em>IEEE Commun. Surveys Tuts.</em>, vol. 23, no. 2, pp. 1398&ndash;1420, 2021.</p>
    <p>[3] M. D. Soltani, A. A. Purwita, Z. Zeng, H. Haas, and M. Safari, &ldquo;Modeling the random orientation of mobile devices: Measurement, analysis and LiFi use case,&rdquo; <em>IEEE Trans. Commun.</em>, vol. 67, no. 3, pp. 2157&ndash;2172, Mar. 2019.</p>
    <p>[4] X. Wu, M. Safari, and H. Haas, &ldquo;Access point selection for hybrid Li-Fi and Wi-Fi networks,&rdquo; <em>IEEE Trans. Commun.</em>, vol. 65, no. 12, pp. 5375&ndash;5385, Dec. 2017.</p>
    <p>[5] Y. Wang, X. Wu, and H. Haas, &ldquo;Load balancing game with shadowing effect for indoor hybrid LiFi/RF networks,&rdquo; <em>IEEE Trans. Wireless Commun.</em>, vol. 16, no. 4, pp. 2366&ndash;2378, Apr. 2017.</p>
    <p>[6] F. P. Kelly, &ldquo;Charging and rate control for elastic traffic,&rdquo; <em>Eur. Trans. Telecommun.</em>, vol. 8, no. 1, pp. 33&ndash;37, 1997.</p>
    <p>[7] A. Lucas, &ldquo;Ising formulations of many NP problems,&rdquo; <em>Frontiers in Physics</em>, vol. 2, art. 5, 2014.</p>
    <p>[8] E. Farhi, J. Goldstone, and S. Gutmann, &ldquo;A quantum approximate optimization algorithm,&rdquo; <em>arXiv preprint arXiv:1411.4028</em>, 2014.</p>
    <p>[9] D. J. Egger, J. Mare&#269;ek, and S. Woerner, &ldquo;Warm-starting quantum optimization,&rdquo; <em>Quantum</em>, vol. 5, p. 479, 2021.</p>
    <p>[10] S. Dimitrov and H. Haas, <em>Principles of LED Light Communications: Towards Networked Li-Fi</em>. Cambridge University Press, 2015.</p>
    <p>[11] S. Hochreiter and J. Schmidhuber, &ldquo;Long short-term memory,&rdquo; <em>Neural Comput.</em>, vol. 9, no. 8, pp. 1735&ndash;1780, 1997.</p>
  </div>

</div>
</body>
</html>
"""


def main() -> None:
    html = build_html()
    browser = find_browser()
    raw_pdf = PAPER_DIR / "_raw_temp.pdf"
    with tempfile.NamedTemporaryFile(mode="w", suffix=".html", encoding="utf-8", delete=False) as tf:
        tf.write(html)
        html_path = Path(tf.name)
    try:
        cmd = [
            browser,
            "--headless=new",
            "--disable-gpu",
            "--no-pdf-header-footer",
            f"--print-to-pdf={raw_pdf}",
            html_path.as_uri(),
        ]
        subprocess.run(cmd, check=True)
        doc = fitz.open(raw_pdf)
        for i, page in enumerate(doc):
            r = page.rect
            page.insert_text(
                fitz.Point(r.width / 2.0 - 3, r.height - 22),
                str(i + 1),
                fontsize=8.5,
                fontname="tiro",
                color=(0, 0, 0),
            )
        doc.save(OUT_PDF, garbage=4, deflate=True)
        n_pages = len(doc)
        doc.close()
        print(f"Built {OUT_PDF} ({n_pages} pages) using {browser}")
    finally:
        html_path.unlink(missing_ok=True)
        raw_pdf.unlink(missing_ok=True)


if __name__ == "__main__":
    main()

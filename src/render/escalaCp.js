/* ── src/render/escalaCp.js ──────────────────────────────────────────────────
 *
 * A faixa da escala de cores do Cp, medida na superfície do corpo.
 *
 *
 * POR QUE A FAIXA NÃO PODE SER FIXA
 * ---------------------------------
 * O Cp vale +1 no ponto de estagnação e desce a −2 ou −3 no pico de sucção de
 * uma asa bem resolvida. Uma escala fixa de −2 a +1 cobre tudo isso — e é
 * exatamente por cobrir tudo que ela não mostra nada: num carro a 32 células e
 * Re de lattice na casa das centenas, quase toda a superfície fica entre −0,4
 * e +0,3, um quinto da paleta, e a carroceria inteira sai pintada de uma cor
 * só. A estagnação no nariz e a sucção sobre o teto existem no campo; a escala
 * é que as esconde.
 *
 * Todo pós-processador de CFD resolve isso do mesmo jeito: a faixa sai dos
 * dados. Aqui, dos PERCENTIS do Cp nas células de fluido encostadas no corpo —
 * percentis e não mínimo e máximo, porque meia dúzia de células num canto de
 * escada têm valores extremos que não são de ninguém, e uma escala esticada
 * até elas volta a achatar todo o resto.
 *
 * A LEGENDA É OBRIGATÓRIA. Uma escala que se ajusta sozinha sem dizer os
 * números das pontas faz dois carros diferentes parecerem igualmente
 * "vermelhos no nariz" com pressões diferentes. O HUD mostra a barra com o
 * mínimo, o zero e o máximo.
 */

/** Faixa de antes da primeira medida: simétrica, do tamanho do Cp de estagnação. */
export const FAIXA_PADRAO = [-1, 1];

/** Largura mínima da escala. Durante a rampa o Cp inteiro cabe em centésimos,
 *  e uma faixa colada nisso pintaria ruído de arredondamento em cores cheias. */
const LARGURA_MINIMA = 0.3;

/**
 * Aplica o controle de contraste: a faixa encolhe em torno do próprio centro.
 * Ganho 1 é a faixa medida; 2 satura na metade dela.
 */
export function faixaComGanho(faixa, ganho = 1) {
  const [a, b] = faixa ?? FAIXA_PADRAO;
  const meio = 0.5 * (a + b);
  const meia = 0.5 * (b - a) / Math.max(ganho, 0.05);
  return [meio - meia, meio + meia];
}

/**
 * As células de fluido encostadas no corpo, como índices DENTRO de uma caixa.
 *
 * Calculado uma vez por montagem: a geometria não muda entre uma medida e a
 * seguinte, só o campo. A caixa é a do corpo com duas células de folga, e é a
 * mesma que se pede a `solver.lerMacrosCaixa`.
 *
 * @param {Uint8Array} corpo  saída de voxelizar().tipo (0 = fluido)
 * @param {object} grade      { nx, ny, nz }
 * @param {object} extentos   { min, tamanho } do corpo, em células
 * @returns {{caixa: object, indices: Uint32Array}}
 */
export function celulasDeSuperficie(corpo, grade, extentos) {
  const { nx, ny, nz } = grade;
  const folga = 2;
  const lim = (v, a, b) => Math.max(a, Math.min(b, v));
  const mn = extentos.min, tam = extentos.tamanho;
  const caixa = {
    x0: lim(Math.floor(mn[0]) - folga, 1, nx - 1),
    x1: lim(Math.ceil(mn[0] + tam[0]) + folga, 1, nx - 1),
    y0: lim(Math.floor(mn[1]) - folga, 1, ny - 1),
    y1: lim(Math.ceil(mn[1] + tam[1]) + folga, 1, ny - 1),
    /* z começa em 1: a linha do piso não é fluido nem corpo. */
    z0: 1,
    z1: lim(Math.ceil(mn[2] + tam[2]) + folga, 2, nz - 1),
  };
  const lx = caixa.x1 - caixa.x0, ly = caixa.y1 - caixa.y0;
  const idx = (x, y, z) => (z * ny + y) * nx + x;
  const fora = [];
  for (let z = caixa.z0; z < caixa.z1; z++) {
    for (let y = caixa.y0; y < caixa.y1; y++) {
      for (let x = caixa.x0; x < caixa.x1; x++) {
        if (corpo[idx(x, y, z)] !== 0) continue;
        const vizinhoSolido =
          corpo[idx(x - 1, y, z)] !== 0 || corpo[idx(x + 1, y, z)] !== 0 ||
          corpo[idx(x, y - 1, z)] !== 0 || corpo[idx(x, y + 1, z)] !== 0 ||
          (z > 1 && corpo[idx(x, y, z - 1)] !== 0) || corpo[idx(x, y, z + 1)] !== 0;
        if (vizinhoSolido) {
          fora.push(((z - caixa.z0) * ly + (y - caixa.y0)) * lx + (x - caixa.x0));
        }
      }
    }
  }
  return { caixa, indices: Uint32Array.from(fora) };
}

/**
 * Percentis do Cp nas células de superfície.
 *
 * @param {Float32Array} macros  saída de lerMacrosCaixa (ux, uy, uz, delta)
 * @param {Uint32Array} indices  de celulasDeSuperficie
 * @param {number} uLb           velocidade de referência, unidades de lattice
 * @returns {number[]|null}      [cpMin, cpMax], ou null se não há o que medir
 */
export function faixaMedida(macros, indices, uLb, { baixo = 0.03, alto = 0.97 } = {}) {
  const n = indices.length;
  if (n < 16 || !macros.length) return null;
  const k = 1 / Math.max(1.5 * uLb * uLb, 1e-12);
  const cp = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const v = macros[indices[i] * 4 + 3] * k;
    if (!Number.isFinite(v)) return null;
    cp[i] = v;
  }
  cp.sort();
  let a = cp[Math.floor(baixo * (n - 1))];
  let b = cp[Math.ceil(alto * (n - 1))];
  if (b - a < LARGURA_MINIMA) {
    const meio = 0.5 * (a + b);
    a = meio - 0.5 * LARGURA_MINIMA;
    b = meio + 0.5 * LARGURA_MINIMA;
  }
  return [a, b];
}

/**
 * Aproxima a faixa em uso da faixa medida, sem saltar.
 *
 * A esteira de um corpo rombudo desprende vórtices e os percentis respiram a
 * cada medida. Uma escala que acompanhasse isso ao pé da letra faria a
 * carroceria inteira pulsar de cor com o campo parado — o olho leria como
 * pressão mudando o que é só a régua mudando.
 */
export function suavizarFaixa(atual, medida, peso = 0.35) {
  if (!medida) return atual;
  if (!atual) return medida;
  return [
    atual[0] + (medida[0] - atual[0]) * peso,
    atual[1] + (medida[1] - atual[1]) * peso,
  ];
}

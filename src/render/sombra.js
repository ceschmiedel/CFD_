/* ── src/render/sombra.js ────────────────────────────────────────────────────
 *
 * A sombra de contato do corpo no piso, como um mapa nx × ny.
 *
 *
 * POR QUE ELA EXISTE
 * ------------------
 * Sem sombra o carro flutua. O olho decide se um objeto está apoiado no chão
 * pelo escurecimento onde os dois se encontram, e sem isso nenhuma perspectiva
 * convence: o modelo parece colado por cima de uma fotografia do piso, e a
 * altura do assoalho — que é metade da aerodinâmica de um carro — deixa de
 * ser legível.
 *
 *
 * O QUE ELA É, E O QUE NÃO É
 * --------------------------
 * É a projeção VERTICAL do corpo voxelizado, mais escura onde ele chega perto
 * do chão, borrada. Não é a sombra de uma fonte de luz: a luz da cena é
 * oblíqua e uma sombra projetada correta cairia para o lado, longe das rodas.
 * O que se quer aqui é o que um estúdio com teto de luz difusa produz — a
 * mancha escura embaixo do carro, que é oclusão e não projeção — e isso sai
 * das colunas do lattice sem traçar raio nenhum.
 *
 * Sai da MESMA voxelização que o solver usa. Se a sombra não bater com a
 * carroceria desenhada, é a malha e o lattice discordando sobre onde o corpo
 * está, e isso é informação.
 */

/**
 * @param {Uint8Array} corpo  saída de voxelizar().tipo (0 = fluido)
 * @param {object} grade      { nx, ny, nz }
 * @returns {Uint8Array}      nx*ny, 0 = sem sombra, 255 = sombra cheia
 */
export function mapaDeSombra(corpo, grade) {
  const { nx, ny, nz } = grade;
  const baixo = new Int16Array(nx * ny).fill(-1);
  let topo = 1, x0 = nx, x1 = 0;
  for (let z = 1; z < nz - 1; z++) {
    for (let y = 1; y < ny - 1; y++) {
      const base = (z * ny + y) * nx;
      for (let x = 1; x < nx - 1; x++) {
        if (corpo[base + x] === 0) continue;
        const c = y * nx + x;
        if (baixo[c] < 0) baixo[c] = z;
        if (z > topo) topo = z;
        if (x < x0) x0 = x;
        if (x > x1) x1 = x;
      }
    }
  }

  /* Mais escura onde o corpo encosta: uma roda no chão dá sombra cheia, o
     teto de um aerofólio a um metro de altura dá uma penumbra fraca. */
  const a = new Float32Array(nx * ny);
  for (let c = 0; c < a.length; c++) {
    if (baixo[c] < 0) continue;
    a[c] = Math.max(0.3, 1 - (baixo[c] - 1) / Math.max(topo * 1.2, 1));
  }

  /*
   * Penumbra em DUAS ESCALAS, somadas.
   *
   * A estreita (3,5% do comprimento do corpo) guarda a forma: dá para ver onde
   * estão as rodas. Sozinha ela fica quase toda ESCONDIDA embaixo do próprio
   * corpo — de qualquer câmera acima do capô não sobra sombra visível, e o
   * carro volta a flutuar. A larga (12%) é o halo que escapa pelos lados, o
   * escurecimento difuso que um objeto pousado num chão claro sempre tem.
   *
   * Cada uma são duas passadas de média móvel separável, que aproximam uma
   * gaussiana. Os raios acompanham o tamanho do corpo em células, senão a
   * mesma sombra é dura no preset Alta e uma mancha sem forma no Mínima.
   */
  const comprimento = Math.max(x1 - x0, 8);
  const borrado = (origem, raio) => {
    let de = Float32Array.from(origem), para = new Float32Array(nx * ny);
    const passada = (passo, n, linhas, salto) => {
      for (let l = 0; l < linhas; l++) {
        const o = l * salto;
        let soma = 0;
        for (let i = -raio; i <= raio; i++) soma += de[o + Math.min(n - 1, Math.max(0, i)) * passo];
        for (let i = 0; i < n; i++) {
          para[o + i * passo] = soma / (2 * raio + 1);
          soma += de[o + Math.min(n - 1, i + raio + 1) * passo]
                - de[o + Math.max(0, i - raio) * passo];
        }
      }
      [de, para] = [para, de];
    };
    for (let k = 0; k < 2; k++) {
      passada(1, nx, ny, nx);     // ao longo de x
      passada(nx, ny, nx, 1);     // ao longo de y
    }
    return de;
  };
  const estreita = borrado(a, Math.max(1, Math.round(comprimento * 0.035)));
  const larga = borrado(a, Math.max(2, Math.round(comprimento * 0.12)));
  for (let c = 0; c < a.length; c++) a[c] = 0.6 * estreita[c] + 0.75 * larga[c];

  const saida = new Uint8Array(nx * ny);
  for (let c = 0; c < saida.length; c++) saida[c] = Math.round(Math.min(1, a[c]) * 255);
  return saida;
}

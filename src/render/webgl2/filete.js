/* ── src/render/webgl2/filete.js ─────────────────────────────────────────────
 *
 * Filetes de fumaça como GEOMETRIA, no caminho WebGL2.
 *
 * O par de src/render/filete.js, e a camada que faltava aqui: sem ela o
 * visitante sem WebGPU só tinha o volume de fumaça, que vive na resolução do
 * lattice e por isso só sabe ser grosso e leitoso — trinta filamentos de 40 cm
 * formam um cobertor por cima do carro, que é o contrário de mostrar por onde
 * o ar passa. O cordão de partículas tem espessura em PIXELS e fica fino a
 * qualquer distância. O raciocínio completo está no cabeçalho do arquivo WGSL.
 *
 *
 * O QUE MUDA SEM COMPUTE
 * ----------------------
 * No WebGPU os pontos moram num storage buffer e dois kernels o atualizam no
 * lugar: um anda com o campo, o outro emite pontos novos na cabeça do anel de
 * cada tubo. Um fragment shader não escreve "no lugar" nem escolhe em que
 * texel escrever — cada texel decide o próprio valor. Então:
 *
 *   textura de PONTOS   M × nTubos, RGBA32F: a linha é o tubo, a coluna é a
 *                       posição no anel. (x, y, z, vivo)
 *   textura de CABEÇAS  nTubos × 1: (cabeça nova, cabeça anterior, quantos
 *                       pontos nasceram neste quadro, distância à origem)
 *
 * e três passes por quadro:
 *
 *   1. ADVECTAR  pontos A → B     cada ponto anda com o campo
 *   2. CABEÇAS   cabeças a → b    lê o ponto mais novo já advectado e decide
 *                                 quantos pontos nascem e onde a cabeça para
 *   3. EMITIR    pontos B → A     cada texel pergunta "sou um dos que nascem
 *                                 agora?"; se for, vira o ponto interpolado na
 *                                 corda origem → mais novo, senão copia
 *
 * A pergunta do passe 3 é a inversão que o fragment shader exige: em vez de o
 * tubo escrever n pontos a partir da cabeça, cada posição do anel calcula a
 * que distância está da cabeça anterior e se cai entre 1 e n.
 *
 * Os pontos terminam o quadro de volta em A, então só as cabeças fazem
 * ping-pong. A origem de cada tubo sai dos uniformes do pente (índice do tubo
 * → coluna e linha), sem textura para ela.
 */

import { CENA, TURBO, PRECISAO, VS_COBERTURA, programa, textura2D } from './comum.js';

const FIL = `
uniform sampler2D uParts;
uniform sampler2D uCab;
uniform vec4 uFilA;    // espaçamento (céls), meia-largura (px), intensidade, M
uniform vec4 uFilB;    // mundo por pixel, nTubos, cor por velocidade (0/1), topo da escala
uniform vec4 uPenteA;  // x, y0, y1, colunas
uniform vec4 uPenteB;  // z0, z1, linhas, _

/* Origem do tubo t: centro da sua casa na grade do pente. */
vec3 origem(int t) {
  int nc = max(int(uPenteA.w), 1);
  int nl = max(int(uPenteB.z), 1);
  float c = float(t % nc), l = float(t / nc);
  return vec3(uPenteA.x,
              uPenteA.y + (c + 0.5) * (uPenteA.z - uPenteA.y) / float(nc),
              uPenteB.x + (l + 0.5) * (uPenteB.y - uPenteB.x) / float(nl));
}`;

/* Amostragem trilinear do campo — `amostrar` pega a célula inteira, o que
   desenha escadinha num cordão que atravessa o domínio. Centro da célula i em
   i + 0,5. */
const TRILINEAR = `
vec3 amostrarTri(vec3 p) {
  vec3 q = clamp(p - 0.5, vec3(0.0), vec3(uDim) - 1.001);
  vec3 i0 = floor(q);
  vec3 f = q - i0;
  vec3 acc = vec3(0.0);
  for (int k = 0; k < 8; k++) {
    vec3 o = vec3(float(k & 1), float((k >> 1) & 1), float((k >> 2) & 1));
    vec3 w = mix(1.0 - f, f, o);
    acc += amostrar(i0 + o + 0.5).xyz * (w.x * w.y * w.z);
  }
  return acc;
}`;

/* ─── passe 1: cada ponto anda com o campo ─── */
const FS_ADVECTAR = `${PRECISAO}
${CENA}
${FIL}
${TRILINEAR}
out vec4 oPonto;

bool dentro(vec3 p) {
  vec3 n = vec3(uDim);
  return p.x >= 1.0 && p.x < n.x - 1.0 && p.y >= 1.0 && p.y < n.y - 1.0
      && p.z >= 0.5 && p.z < n.z - 1.0;
}

void main() {
  vec4 p = texelFetch(uParts, ivec2(gl_FragCoord.xy), 0);
  if (p.w < 0.5) { oPonto = p; return; }

  /* Euler subdividido, como as rasantes: o renderizador escolhe os subpassos
     para cada pedaço ficar perto de uma célula e meia. */
  vec3 np = p.xyz;
  int nSub = max(int(uRelogio.y), 1);
  float dt = uRelogio.x / float(nSub);
  bool morta = false;
  for (int k = 0; k < nSub; k++) {
    vec3 u = amostrarTri(np);
    /* Campo nulo é o interior do corpo (ou o piso): a fumaça para na
       superfície, e a linha termina ali. */
    if (length(u) < 1e-5) { morta = true; break; }
    np += u * dt;
  }
  oPonto = vec4(np, (morta || !dentro(np)) ? 0.0 : 1.0);
}`;

/* ─── passe 2: uma decisão por tubo ─── */
const FS_CABECAS = `${PRECISAO}
${CENA}
${FIL}
out vec4 oCab;
void main() {
  int t = int(gl_FragCoord.x);
  int M = int(uFilA.w);
  int h = int(texelFetch(uCab, ivec2(t, 0), 0).r + 0.5);
  vec4 nova = texelFetch(uParts, ivec2(h, t), 0);

  /* Sem ponto vivo na cabeça — começo, ou o ponto morreu num campo parado —
     começa um cordão novo na origem. Marcado com n = -1. */
  if (nova.w < 0.5) {
    oCab = vec4(float((h + 1) % M), float(h), -1.0, 0.0);
    return;
  }
  /* Emissão por DISTÂNCIA, não por quadro: a cada "espaçamento" de células
     percorridas desde a origem nasce um ponto. O cordão fica com a mesma
     densidade de pontos a 5 e a 90 m/s. */
  float d = distance(nova.xyz, origem(t));
  float n = min(floor(d / uFilA.x), 8.0);
  oCab = vec4(float((h + int(n)) % M), float(h), n, d);
}`;

/* ─── passe 3: cada posição do anel pergunta se nasce agora ─── */
const FS_EMITIR = `${PRECISAO}
${CENA}
${FIL}
out vec4 oPonto;
void main() {
  ivec2 tc = ivec2(gl_FragCoord.xy);
  int M = int(uFilA.w);
  vec4 c = texelFetch(uCab, ivec2(tc.y, 0), 0);
  int hAnt = int(c.y + 0.5);
  /* Quantas casas à frente da cabeça anterior este texel está, no anel. */
  int j = (tc.x - hAnt + M) % M;
  vec4 eu = texelFetch(uParts, tc, 0);

  if (c.z < -0.5) {
    oPonto = j == 1 ? vec4(origem(tc.y), 1.0) : eu;
    return;
  }
  if (j >= 1 && float(j) <= c.z + 0.5) {
    /* j = 1 é o ponto mais longe da origem (nasce primeiro, fica mais velho);
       j = n é o mais perto. Interpolado na corda origem → mais novo, que é o
       caminho de um quadro num trecho de corrente livre. */
    vec3 o = origem(tc.y);
    vec3 nova = texelFetch(uParts, ivec2(hAnt, tc.y), 0).xyz;
    float f = 1.0 - float(j) * uFilA.x / max(c.w, 1e-6);
    oPonto = vec4(mix(o, nova, f), 1.0);
    return;
  }
  oPonto = eu;
}`;

/* Uma instância por segmento (ponto k → ponto k+1 do mesmo tubo), seis
   vértices por fita, largura em PIXELS. */
const VS_FILETE = `${PRECISAO}
${CENA}
${TURBO}
${FIL}
out vec2 vUv;
out vec4 vCor;

void main() {
  int M = int(uFilA.w);
  int t = gl_InstanceID / M;
  int k = gl_InstanceID % M;
  int h = int(texelFetch(uCab, ivec2(t, 0), 0).r + 0.5);
  vec4 a = texelFetch(uParts, ivec2(k, t), 0);
  vec4 b = texelFetch(uParts, ivec2((k + 1) % M, t), 0);

  /* A costura do anel (mais nova → mais velha) e qualquer ponta morta: fora
     do volume de recorte, e o rasterizador descarta. */
  if (k == h || a.w < 0.5 || b.w < 0.5) {
    gl_Position = vec4(0.0, 0.0, 2.0, 1.0);
    vUv = vec2(0.0);
    vCor = vec4(0.0);
    return;
  }

  vec3 pa = paraMundo(a.xyz);
  vec3 pb = paraMundo(b.xyz);
  vec2 q[6] = vec2[6](vec2(0.0, -1.0), vec2(1.0, -1.0), vec2(1.0, 1.0),
                      vec2(0.0, -1.0), vec2(1.0, 1.0), vec2(0.0, 1.0));
  vec2 tq = q[gl_VertexID];
  vec3 pos = mix(pa, pb, tq.x);

  vec3 eixo = pb - pa;
  float comp = length(eixo);
  vec3 dir = comp > 1e-9 ? eixo / comp : vec3(1.0, 0.0, 0.0);
  vec3 paraOlho = normalize(uOlho - pos);
  vec3 lat = cross(dir, paraOlho);
  if (length(lat) < 1e-4) { lat = cross(dir, vec3(0.0, 0.0, 1.0)); }
  if (length(lat) < 1e-4) { lat = vec3(0.0, 1.0, 0.0); }
  lat = normalize(lat);

  float dist = length(uOlho - pos);
  float esp = dist * uFilB.x * uFilA.y;
  gl_Position = uViewProj * vec4(pos + lat * (esp * tq.y), 1.0);
  vUv = tq;

  /* Idade: 0 na cabeça, 1 na cauda. Só o fim do cordão desvanece. */
  float idade = float((h + M - k) % M) / float(M);
  float fade = 1.0 - smoothstep(0.8, 1.0, idade);
  /* A fumaça acumula onde o ar desacelera: mesma vazão, menos velocidade,
     mais fumaça por metro. */
  float v = length(amostrar(a.xyz).xyz) / max(uEscala.w, 1e-6);
  float acumulo = clamp(0.55 / max(v, 0.25), 0.7, 2.2);
  /* Branco de fumaça de glicol, ou turbo em |u|/U∞ — a mesma paleta do Cp, e
     a coincidência é a lição: filete vermelho ao lado de carroceria azul. */
  vec3 branco = vec3(1.0, 0.97, 0.92);
  vec3 rgb = uFilB.z > 0.5 ? turbo(v / max(uFilB.w, 1e-3)) : branco;
  vCor = vec4(rgb, uFilA.z * fade * acumulo);
}`;

const FS_FILETE = `${PRECISAO}
in vec2 vUv;
in vec4 vCor;
out vec4 oCor;
void main() {
  float perfil = 1.0 - smoothstep(0.45, 1.0, abs(vUv.y));
  float a = vCor.a * perfil;
  oCor = vec4(vCor.rgb * a, a);      // aditivo, pré-multiplicado
}`;

export class FiletesGL {
  /**
   * @param {WebGL2RenderingContext} gl
   * @param {object} solver  fornece nx/ny/nz
   * @param {object} [opt]
   * @param {number} [opt.pontosPorTubo]  tamanho do anel de cada tubo
   * @param {number} [opt.maxTubos]       teto de tubos (as texturas são fixas)
   */
  constructor(gl, solver, { pontosPorTubo = 640, maxTubos = 300 } = {}) {
    this.gl = gl;
    this.solver = solver;
    this.M = pontosPorTubo;
    this.maxTubos = maxTubos;
    this.nTubos = 0;
    /* Os mesmos valores do caminho WGSL — ver os comentários lá. */
    this.params = {
      colunas: 9,
      linhas: 6,
      espacamento: 1.0,
      larguraPixels: 0.9,
      intensidade: 0.9,
      corVelocidade: true,
      escalaCor: 1.5,
    };
  }

  preparar() {
    const gl = this.gl;
    this.progs ??= {
      advectar: programa(gl, VS_COBERTURA, FS_ADVECTAR, 'filete-advectar'),
      cabecas: programa(gl, VS_COBERTURA, FS_CABECAS, 'filete-cabecas'),
      emitir: programa(gl, VS_COBERTURA, FS_EMITIR, 'filete-emitir'),
      desenho: programa(gl, VS_FILETE, FS_FILETE, 'filete'),
    };
    this.destruir();

    const fbo = (t) => {
      const f = gl.createFramebuffer();
      gl.bindFramebuffer(gl.FRAMEBUFFER, f);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, t, 0);
      return f;
    };
    this.parts = [0, 1].map(() => textura2D(gl, this.M, this.maxTubos, gl.RGBA32F));
    this.cab = [0, 1].map(() => textura2D(gl, this.maxTubos, 1, gl.RGBA32F));
    this.fboParts = this.parts.map(fbo);
    this.fboCab = this.cab.map(fbo);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    this.cabFrente = 0;

    if (this.rake) this._recalcularGrade();
    else this.limpar();
  }

  /**
   * O pente NA ESCALA DO CORPO: 1,25 da altura e 1,1 da largura, com a
   * primeira linha rente ao chão — onde estão o assoalho, as rodas e o
   * difusor. Os mesmos números do caminho WGSL.
   */
  posicionarRake(extentos) {
    const e = extentos;
    const largura = Math.max(e.tamanho[1], 4);
    const altura = Math.max(e.tamanho[2], 4);
    this.rake = {
      x: Math.max(3, e.min[0] - Math.max(8, e.tamanho[0] * 0.4)),
      y0: Math.max(1.5, e.centro[1] - largura * 0.55),
      y1: Math.min(this.solver.ny - 2.5, e.centro[1] + largura * 0.55),
      z0: 1.0,
      z1: Math.min(this.solver.nz - 2.5, altura * 1.25),
    };
    this._recalcularGrade();
  }

  definirGrade({ colunas, linhas } = {}) {
    if (colunas > 0) this.params.colunas = Math.round(colunas);
    if (linhas > 0) this.params.linhas = Math.round(linhas);
    this._recalcularGrade();
  }

  _recalcularGrade() {
    if (!this.rake || !this.parts) return;
    const nc = Math.max(1, this.params.colunas);
    /* O teto de tubos corta LINHAS inteiras: a origem de cada tubo sai do
       índice (coluna = t % nc), e uma linha pela metade ficaria torta. */
    const nl = Math.max(1, Math.min(this.params.linhas, Math.floor(this.maxTubos / nc)));
    this._nc = nc; this._nl = nl;
    this.nTubos = nc * nl;
    this.limpar();
  }

  /** Apaga os cordões; eles renascem do pente nos quadros seguintes. */
  limpar() {
    const gl = this.gl;
    if (!this.fboParts) return;
    for (const f of [...this.fboParts, ...this.fboCab]) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, f);
      gl.drawBuffers([gl.COLOR_ATTACHMENT0]);
      gl.clearBufferfv(gl.COLOR, 0, [0, 0, 0, 0]);
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  }

  _uniformes({ u }, unidade, { parts, cab, mundoPorPixel = 0 }) {
    const gl = this.gl;
    const p = this.params, r = this.rake;
    gl.activeTexture(gl.TEXTURE0 + unidade);
    gl.bindTexture(gl.TEXTURE_2D, parts);
    gl.uniform1i(u.uParts, unidade);
    gl.activeTexture(gl.TEXTURE0 + unidade + 1);
    gl.bindTexture(gl.TEXTURE_2D, cab);
    gl.uniform1i(u.uCab, unidade + 1);
    gl.uniform4f(u.uFilA, p.espacamento, p.larguraPixels, p.intensidade, this.M);
    gl.uniform4f(u.uFilB, mundoPorPixel, this.nTubos, p.corVelocidade ? 1 : 0, p.escalaCor);
    gl.uniform4f(u.uPenteA, r.x, r.y0, r.y1, this._nc);
    gl.uniform4f(u.uPenteB, r.z0, r.z1, this._nl, 0);
  }

  /**
   * Os três passes do quadro. O chamador deixa um VAO sem atributos ligado.
   *
   * @param {function} ligarCena  liga os uniformes da cena num programa e
   *                              devolve a primeira unidade de textura livre
   */
  avancar(ligarCena) {
    if (!this.nTubos || !this.rake) return;
    const gl = this.gl;
    const { M, nTubos } = this;
    gl.disable(gl.BLEND);
    gl.disable(gl.DEPTH_TEST);
    gl.depthMask(false);

    const passe = (prog, alvo, w, h, texturas) => {
      const un = ligarCena(prog);
      this._uniformes(prog, un, texturas);
      gl.bindFramebuffer(gl.FRAMEBUFFER, alvo);
      gl.drawBuffers([gl.COLOR_ATTACHMENT0]);
      gl.viewport(0, 0, w, h);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    };

    const a = this.cabFrente, b = 1 - a;
    passe(this.progs.advectar, this.fboParts[1], M, nTubos,
      { parts: this.parts[0], cab: this.cab[a] });
    passe(this.progs.cabecas, this.fboCab[b], nTubos, 1,
      { parts: this.parts[1], cab: this.cab[a] });
    passe(this.progs.emitir, this.fboParts[0], M, nTubos,
      { parts: this.parts[1], cab: this.cab[b] });
    this.cabFrente = b;
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  }

  /** Desenha no framebuffer ligado. O chamador cuida de blend e profundidade. */
  desenhar(ligarCena, mundoPorPixel) {
    if (!this.nTubos || !this.rake) return;
    const gl = this.gl;
    const prog = this.progs.desenho;
    const un = ligarCena(prog);
    this._uniformes(prog, un,
      { parts: this.parts[0], cab: this.cab[this.cabFrente], mundoPorPixel });
    gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, this.nTubos * this.M);
  }

  destruir() {
    const gl = this.gl;
    for (const t of [...(this.parts ?? []), ...(this.cab ?? [])]) gl.deleteTexture(t);
    for (const f of [...(this.fboParts ?? []), ...(this.fboCab ?? [])]) gl.deleteFramebuffer(f);
    this.parts = this.cab = this.fboParts = this.fboCab = null;
  }
}

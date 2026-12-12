/* ── src/render/renderer.js ──────────────────────────────────────────────────
 *
 * A visualização, desenhada a partir do estado do lattice.
 *
 * A regra que governa este arquivo: TUDO O QUE APARECE NA TELA É O CAMPO
 * RESOLVIDO. Nenhuma partícula segue uma curva analítica, nenhuma linha de
 * corrente é um decalque desenhado em volta do corpo, nenhuma cor vem de uma
 * função do espaço. As partículas leem a velocidade das células em que estão;
 * o Cp na carroceria lê a densidade da célula adjacente. Se o solver estiver
 * errado, a imagem fica errada junto — e é assim que tem de ser, porque uma
 * imagem bonita que não depende do solver é um enfeite que mente.
 *
 * (O app anterior deste repositório desenhava exatamente esse enfeite: as
 * "streamlines 3D" eram um bump gaussiano analítico e a "animação do túnel de
 * vento" eram cem marcadores transladando em x. Nenhum dos dois tocava no
 * campo resolvido.)
 *
 *
 * AS TRÊS CAMADAS
 * ---------------
 * ESTEIRAS. Partículas advectadas pelo campo, desenhadas como segmentos entre
 * a posição anterior e a atual. Segmentos e não pontos porque um ponto de um
 * pixel some numa tela grande e não mostra direção; um traço mostra as duas
 * coisas de graça, e o comprimento dele já é a velocidade.
 *
 * CARROCERIA COM Cp. O corpo é desenhado com os triângulos originais — não
 * com os voxels — e colorido pela pressão do fluido ao lado. Ver o Cp na
 * superfície é o que transforma "tem ar passando" em "é AQUI que o arrasto
 * nasce".
 *
 * PISO. Uma grade, para a esteira rolante ter contra o que ser lida. Sem
 * referência de chão a cena flutua e o olho perde a escala. Com a esteira
 * ligada a grade ROLA, à velocidade do cinto — não é enfeite: é o que a
 * condição de contorno diz que o chão está fazendo, e um piso desenhado parado
 * embaixo de um cinto que se move é a imagem contando outra coisa que a
 * simulação.
 *
 * RASANTES. Traços rente ao chão, para a cena ter velocidade. Ver rasante.js:
 * é o que falta para um túnel estacionário não parecer um carro de enfeite
 * dentro de uma caixa.
 */

import { Orbita, inversa, ligarOrbita } from './mat4.js';
import { CENA, TURBO, CENA_BYTES } from './comum.js';
import { VolumeFumaca } from './fumaca.js';
import { faixaComGanho } from './escalaCp.js';
import { mapaDeSombra } from './sombra.js';

/* Amostras do passe opaco. Quatro é o que o WebGPU garante em todo adaptador
 * e o bastante para a silhueta da carroceria e as linhas da grade pararem de
 * serrilhar; os traços e filetes, que são fitas de um pixel, agradecem mais. */
const AMOSTRAS = 4;
import { Rasantes } from './rasante.js';
import { Filetes } from './filete.js';

/* ───────────────────────────────────────────────────────────────── esteiras */

const SHADER_ADVECCAO = `
${CENA}
struct Part { pos: vec4<f32>, ant: vec4<f32> };
@group(0) @binding(2) var<storage, read_write> parts: array<Part>;
@group(0) @binding(3) var<storage, read> tipo: array<u32>;

fn hash(n: u32) -> f32 {
  var x = n * 747796405u + 2891336453u;
  x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
  return f32((x >> 22u) ^ x) / 4294967296.0;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= arrayLength(&parts)) { return; }

  var p = parts[i].pos;
  let m = amostrar(p.xyz);

  // As partículas andam MUITO mais rápido que o fluido, de propósito. A
  // velocidade de lattice é ~0,05 célula por passo: com dt pequeno, o traço
  // entre a posição anterior e a atual mede fração de célula, o que num
  // domínio de 320 células projetado numa tela de 800 pixels dá MENOS DE UM
  // PIXEL. As esteiras existiam e eram invisíveis.
  //
  // O que se preserva é a FORMA do campo, não a escala do tempo — e a tela
  // mostra o tempo físico separadamente, para ninguém confundir os dois.
  //
  // O passo vem do relógio comum (C.relogio), o mesmo das rasantes, da fumaça
  // e do piso: ele reproduz tempo físico a ritmo constante, o que faz o
  // deslocamento na tela seguir os metros por segundo do controle. Um dt fixo
  // aqui — que era o que havia — deixava esta camada andando igual a 5 e a
  // 90 m/s enquanto o resto da cena acelerava.
  //
  // Euler com passo grande erra a trajetória em curva fechada, então o passo é
  // subdividido: mesmo comprimento de traço, caminho muito mais fiel em volta
  // dos cantos, que é justamente onde o olho procura a separação.
  let nSub = max(u32(C.relogio.y), 1u);
  let dt = C.relogio.x / f32(nSub);
  var np = p.xyz;
  for (var k = 0u; k < nSub; k = k + 1u) {
    np = np + amostrar(np).xyz * dt;
  }

  p.w = p.w - 1.0;
  let n = vec3<f32>(f32(C.dim.x), f32(C.dim.y), f32(C.dim.z));
  let fora = np.x >= n.x - 1.0 || np.x < 1.0 || np.y < 1.0 || np.y >= n.y - 1.0
          || np.z < 0.5 || np.z >= n.z - 1.0;
  // Uma partícula que entrou no corpo (o campo lá é zero) fica parada para
  // sempre e vira um ponto morto na tela; renascer é mais barato que evitar.
  let presa = length(m.xyz) < 1e-5;

  if (fora || presa || p.w <= 0.0) {
    let s = i * 3u + u32(C.opcoes.z) * 7919u;
    np = vec3<f32>(2.0 + hash(s) * 3.0,
                   2.0 + hash(s + 1u) * (n.y - 4.0),
                   0.5 + hash(s + 2u) * (n.z - 2.0));
    p.w = 220.0 + hash(s + 5u) * 260.0;
    parts[i].ant = vec4<f32>(np, 0.0);   // sem rastro no quadro do renascimento
  } else {
    parts[i].ant = vec4<f32>(p.xyz, 1.0);
  }
  parts[i].pos = vec4<f32>(np, p.w);
}`;

const SHADER_ESTEIRAS = `
${CENA}
${TURBO}
struct Part { pos: vec4<f32>, ant: vec4<f32> };
@group(0) @binding(2) var<storage, read> parts: array<Part>;

struct Saida { @builtin(position) pos: vec4<f32>, @location(0) cor: vec4<f32> };

@vertex
fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> Saida {
  let p = parts[ii];
  let a = select(p.pos.xyz, p.ant.xyz, vi == 0u);
  var o: Saida;
  o.pos = C.viewProj * vec4<f32>(paraMundo(a), 1.0);
  let v = length(amostrar(p.pos.xyz).xyz) / max(C.escala.w, 1e-6);
  // desvanece nas pontas da vida para o renascimento não piscar
  let vida = clamp(p.pos.w / 90.0, 0.0, 1.0);
  o.cor = vec4<f32>(turbo(v * 0.55), p.ant.w * vida * 0.85);
  return o;
}

@fragment
fn fs(e: Saida) -> @location(0) vec4<f32> { return e.cor; }`;

/* ─────────────────────────────────────────────────────── carroceria com Cp */

const SHADER_CORPO = `
${CENA}
${TURBO}
@group(0) @binding(2) var<storage, read> tipo: array<u32>;

struct Saida {
  @builtin(position) pos: vec4<f32>,
  @location(0) mundo: vec3<f32>,
  @location(1) lattice: vec3<f32>,
};

@vertex
fn vs(@location(0) p: vec3<f32>) -> Saida {
  var o: Saida;
  o.lattice = p;
  o.mundo = paraMundo(p);
  o.pos = C.viewProj * vec4<f32>(o.mundo, 1.0);
  return o;
}

// A normal sai das derivadas de tela da posição de mundo. Evita subir um
// buffer de normais e, mais importante, dá a normal da FACE — que é a certa
// para uma malha importada, onde os vértices podem ser compartilhados entre
// painéis que não deveriam ser suavizados juntos.
fn ehSolido(p: vec3<f32>) -> bool {
  let n = vec3<i32>(i32(C.dim.x), i32(C.dim.y), i32(C.dim.z));
  let q = clamp(vec3<i32>(p), vec3<i32>(0), n - vec3<i32>(1));
  let t = tipo[u32(q.z) * C.dim.x * C.dim.y + u32(q.y) * C.dim.x + u32(q.x)];
  return t == 1u || t == 4u || t == 7u;
}

/*
 * A pressão num ponto, interpolada entre os oito centros de célula vizinhos —
 * contando só os que são FLUIDO.
 *
 * Ler a célula inteira (o que amostrar() faz) pinta a carroceria em ladrilhos
 * do tamanho de um voxel: a 32 células no corpo, cada painel vira meia dúzia
 * de quadrados de cor chapada. A trilinear devolve o gradiente que o campo
 * tem. As células sólidas ficam fora da média porque a densidade dentro do
 * corpo não é pressão de nada, e misturá-la puxaria a cor da superfície para
 * um valor que não existe no escoamento.
 */
fn deltaSuave(p: vec3<f32>) -> f32 {
  let q = p - 0.5;
  let i0 = floor(q);
  let f = q - i0;
  var soma = 0.0;
  var peso = 0.0;
  for (var k = 0u; k < 8u; k = k + 1u) {
    let o = vec3<f32>(f32(k & 1u), f32((k >> 1u) & 1u), f32((k >> 2u) & 1u));
    let c = i0 + o + 0.5;
    if (ehSolido(c)) { continue; }
    let w3 = mix(1.0 - f, f, o);
    let w = w3.x * w3.y * w3.z + 1e-4;
    soma = soma + amostrar(c).w * w;
    peso = peso + w;
  }
  if (peso <= 0.0) { return amostrar(p).w; }
  return soma / peso;
}

@fragment
fn fs(e: Saida) -> @location(0) vec4<f32> {
  // A normal sai das derivadas de tela, então ela aponta para a câmera e não
  // necessariamente para FORA do corpo. Para iluminar tanto faz; para amostrar
  // a pressão não: metade das vezes o ponto cairia dentro do corpo, onde a
  // densidade não significa nada. Tentamos os dois lados e ficamos com o que
  // está no fluido.
  var n = normalize(cross(dpdx(e.mundo), dpdy(e.mundo)));

  var fora = e.lattice + n * 1.8;
  if (ehSolido(fora)) { fora = e.lattice - n * 1.8; }
  let delta = deltaSuave(fora);

  // Cp = (p - p_inf) / (1/2 rho U^2). No lattice p = c_s^2 * delta com
  // c_s^2 = 1/3 e rho = 1, então Cp = delta / (1.5 u_lb^2).
  let cp = delta / max(1.5 * C.escala.w * C.escala.w, 1e-12);

  var base = vec3<f32>(0.72, 0.74, 0.78);
  // A FAIXA DA ESCALA VEM DO QUE ESTÁ NA SUPERFÍCIE (C.relogio.zw, medida
  // pelo app nos percentis do Cp em volta do corpo). Uma faixa fixa de -2 a
  // +1 cobre qualquer corpo e por isso não mostra nenhum: um carro inteiro
  // cabe num sexto dela e sai pintado de uma cor só. Azul na sucção, vermelho
  // na estagnação — a convenção de todo relatório de túnel, e a legenda no
  // HUD diz os números das pontas.
  if (C.opcoes.x > 0.5) {
    let faixa = max(C.relogio.w - C.relogio.z, 1e-4);
    base = turbo(clamp((cp - C.relogio.z) / faixa, 0.0, 1.0));
  }

  /*
   * A LUZ. Três termos, e cada um responde por uma coisa que faltava.
   *
   * A normal das derivadas de tela não tem lado: aponta para a câmera ou para
   * longe conforme a ordem dos vértices da malha importada, e uma malha de
   * internet tem as duas misturadas. Viramos para o observador — o que se vê
   * de uma face é sempre o lado que está virado para quem olha.
   *
   * AMBIENTE DE HEMISFÉRIO, e não uma constante: a face que olha para cima
   * recebe o céu, a que olha para baixo recebe o chão escuro. É o que separa o
   * teto das laterais e do assoalho sem depender de onde a luz direta bate —
   * com a constante de antes, tudo o que estava fora da luz tinha o mesmo
   * cinza e o carro perdia o volume.
   *
   * ESPECULAR COM O VETOR DE VISTA DE VERDADE. Havia aqui um brilho calculado
   * contra um eixo fixo (0,0,1): ele ficava parado no mundo enquanto a câmera
   * girava, que é o contrário do que um reflexo faz. O meio-vetor entre a luz
   * e o olho o põe onde ele pertence, e ele passa a deslizar sobre os painéis
   * quando a cena gira — a pista mais forte de curvatura que existe.
   *
   * FRESNEL na borda: toda superfície reflete mais em ângulo rasante. É o fio
   * de luz na silhueta que descola o carro do fundo escuro.
   *
   * O especular e o Fresnel são baixos de propósito quando o Cp está pintado:
   * a cor ali é um NÚMERO, e um brilho forte por cima muda o número que se lê.
   */
  let vista = normalize(C.olho.xyz - e.mundo);
  if (dot(n, vista) < 0.0) { n = -n; }
  let luz = normalize(vec3<f32>(0.4, 0.7, 0.9));
  let ceu = vec3<f32>(0.62, 0.68, 0.80);
  let chao = vec3<f32>(0.14, 0.15, 0.18);
  let ambiente = mix(chao, ceu, n.z * 0.5 + 0.5);
  let dif = max(dot(n, luz), 0.0);
  let meioVetor = normalize(luz + vista);
  let esp = pow(max(dot(n, meioVetor), 0.0), 56.0);
  let fresnel = pow(1.0 - max(dot(n, vista), 0.0), 4.0);
  let brilho = select(1.0, 0.45, C.opcoes.x > 0.5);

  let cor = base * (ambiente * 0.62 + vec3<f32>(dif * 0.70))
          + vec3<f32>(esp * 0.55 * brilho)
          + ceu * (fresnel * 0.22 * brilho);
  return vec4<f32>(cor, 1.0);
}`;

/* ────────────────────────────────────────────────────────────────────  piso */

const SHADER_PISO = `
${CENA}
@group(0) @binding(4) var sombraTex: texture_2d<f32>;
@group(0) @binding(5) var sombraAm: sampler;
struct Saida { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32> };

@vertex
fn vs(@builtin(vertex_index) vi: u32) -> Saida {
  var q = array<vec2<f32>, 6>(
    vec2<f32>(0.0,0.0), vec2<f32>(1.0,0.0), vec2<f32>(1.0,1.0),
    vec2<f32>(0.0,0.0), vec2<f32>(1.0,1.0), vec2<f32>(0.0,1.0));
  let t = q[vi];
  var o: Saida;
  o.uv = t;
  // O piso é o chão do domínio inteiro, então ele passa por paraMundo como
  // qualquer outra coisa — senão a grade deixa de casar com o lattice.
  let p = vec3<f32>(t.x * f32(C.dim.x), t.y * f32(C.dim.y), 0.0);
  o.pos = C.viewProj * vec4<f32>(paraMundo(p), 1.0);
  return o;
}

@fragment
fn fs(e: Saida) -> @location(0) vec4<f32> {
  let g = vec2<f32>(f32(C.dim.x), f32(C.dim.y)) / 16.0;
  /* A grade rola com o cinto. O deslocamento chega em células e a grade se
   * repete a cada 16 delas, então o renderizador o mantém dentro de um período
   * — em float32, um acumulado de milhares de células perderia a fração e a
   * grade começaria a andar aos trancos. */
  let uv = vec2<f32>(e.uv.x - C.opcoes.w / f32(C.dim.x), e.uv.y);
  let l = abs(fract(uv * g) - 0.5) / fwidth(uv * g);
  let linha = 1.0 - min(min(l.x, l.y), 1.0);
  /* A sombra de contato do corpo — ver sombra.js. Escurece a cor E fecha a
   * transparência: o piso é translúcido sobre o fundo, e uma sombra que só
   * escurecesse a cor ficaria lavada pelo horizonte claro atrás dela. */
  let s = textureSampleLevel(sombraTex, sombraAm, e.uv, 0.0).r;
  /* O piso é o chão do domínio e o domínio acaba: sem esmaecer, a borda é um
   * retângulo cortado a régua flutuando no fundo. Some nos últimos 6%. */
  let bx = min(e.uv.x, 1.0 - e.uv.x);
  let by = min(e.uv.y, 1.0 - e.uv.y);
  let borda = smoothstep(0.0, 0.06, bx) * smoothstep(0.0, 0.10, by);
  let cor = (vec3<f32>(0.16, 0.19, 0.24) + linha * 0.10) * (1.0 - 0.72 * s);
  let alfa = (0.55 + linha * 0.25) * borda;
  return vec4<f32>(cor, mix(alfa, 1.0, 0.55 * s * borda));
}`;

/* ─────────────────────────────────────────────────────────────────── fundo */

/*
 * O fundo: um gradiente com horizonte, desenhado antes de tudo.
 *
 * Uma cor chapada não tem em cima nem embaixo. Com o piso translúcido por
 * cima, o resultado era um plano de grade suspenso no nada — e uma faixa
 * preta no alto da tela, sem leitura de onde fica o chão quando a câmera
 * inclina. O gradiente sai da direção do raio de cada pixel no MUNDO, então o
 * horizonte fica onde o horizonte está e gira com a câmera: claro e frio na
 * linha do chão, escurecendo para o zênite, e um tom de asfalto abaixo dela
 * que continua o piso além da borda do domínio.
 *
 * O ruído de um bit no fim não é enfeite: um gradiente escuro em 8 bits tem
 * poucas dezenas de níveis de um lado ao outro da tela e sai em faixas.
 */
const SHADER_FUNDO = `
${CENA}
struct Saida { @builtin(position) pos: vec4<f32>, @location(0) ndc: vec2<f32> };

@vertex
fn vs(@builtin(vertex_index) vi: u32) -> Saida {
  var v = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
  var o: Saida;
  o.ndc = v[vi];
  o.pos = vec4<f32>(v[vi], 1.0, 1.0);
  return o;
}

@fragment
fn fs(e: Saida) -> @location(0) vec4<f32> {
  let h = C.invViewProj * vec4<f32>(e.ndc, 1.0, 1.0);
  let dir = normalize(h.xyz / h.w - C.olho.xyz);
  let horizonte = vec3<f32>(0.150, 0.180, 0.235);
  let zenite = vec3<f32>(0.020, 0.024, 0.034);
  let asfalto = vec3<f32>(0.052, 0.060, 0.078);
  var cor = mix(horizonte, zenite, pow(clamp(dir.z, 0.0, 1.0), 0.42));
  if (dir.z < 0.0) {
    cor = mix(horizonte * 0.82, asfalto, smoothstep(0.0, 0.16, -dir.z));
  }
  cor = cor + (hash12(e.pos.xy) - 0.5) / 255.0;
  return vec4<f32>(cor, 1.0);
}`;

/* ──────────────────────────────────────────────────────────────────── classe */


export class Renderer {
  constructor(device, canvas) {
    this.device = device;
    this.canvas = canvas;
    this.ctx = canvas.getContext('webgpu');
    this.formato = navigator.gpu.getPreferredCanvasFormat();
    this.ctx.configure({ device, format: this.formato, alphaMode: 'opaque' });
    this.camera = new Orbita({ alvo: [0, 0, 0.35], distancia: 2.6 });
    this.opcoes = {
      cp: true, ganhoCp: 1.0, esteiras: false, corpo: true, fumaca: false,
      rasantes: true,
      /* Filetes como geometria (filete.js) são o padrão; o volume fica atrás
       * do seletor para comparação. Ver o cabeçalho de filete.js. */
      filetes: true,
      /* Velocidade do cinto em unidades de lattice, escrita pelo app a cada
       * ajuste de escoamento. Zero com a esteira desligada — e aí a grade do
       * piso fica parada, que é o que um chão fixo faz. */
      uCinto: 0,
    };
    this.nParticulas = 0;
    this.quadro = 0;
    this.deslocPiso = 0;
    this._ligarInteracao();
  }

  /*
   * Órbita com um ponteiro, zoom com dois.
   *
   * Os ponteiros ativos ficam num mapa em vez de num par de variáveis porque no
   * celular a roda do mouse não existe: sem pinça não há como aproximar, e um
   * carro visto de longe num domínio dez vezes mais comprido que ele é o app
   * inteiro reduzido a alguns pixels. Rastrear cada pointerId separadamente é o
   * que permite distinguir "um dedo arrastando" de "dois dedos abrindo".
   *
   * Com dois dedos na tela a rotação é suspensa: durante uma pinça os dois
   * ponteiros se movem, e aplicar o giro de cada um faria a câmera cambalear
   * junto com o zoom.
   */
  _ligarInteracao() {
    ligarOrbita(this.canvas, this.camera);
  }

  /** Prepara pipelines para um solver — refeito quando a resolução muda. */
  async preparar(solver, { nParticulas = 60000 } = {}) {
    const d = this.device;
    this.solver = solver;
    this.nParticulas = nParticulas;

    this.uCena?.destroy();
    this.uCena = d.createBuffer({
      size: CENA_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    this.bufParts?.destroy();
    this.bufParts = d.createBuffer({
      size: nParticulas * 32,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    /* Semeadas fora do domínio com vida zero: o primeiro passo de advecção as
     * renasce em posições válidas, então não há um quadro inicial com todas as
     * partículas empilhadas na origem. */
    const semente = new Float32Array(nParticulas * 8);
    for (let i = 0; i < nParticulas; i++) semente[i * 8 + 3] = -1;
    d.queue.writeBuffer(this.bufParts, 0, semente);

    const vis = GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT | GPUShaderStage.COMPUTE;
    this.layout = d.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: vis, buffer: { type: 'uniform' } },
        { binding: 1, visibility: vis, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: vis, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: vis, buffer: { type: 'read-only-storage' } },
      ],
    });
    this.layoutAdv = d.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
      ],
    });

    const plr = d.createPipelineLayout({ bindGroupLayouts: [this.layout] });
    const pla = d.createPipelineLayout({ bindGroupLayouts: [this.layoutAdv] });

    const mod = (code) => d.createShaderModule({ code });
    const alvo = [{
      format: this.formato,
      blend: {
        color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha' },
        alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' },
      },
    }];
    const prof = {
      depthWriteEnabled: true, depthCompare: 'less', format: 'depth24plus',
    };
    const ms = { count: AMOSTRAS };

    this.pAdv = d.createComputePipeline({
      layout: pla, compute: { module: mod(SHADER_ADVECCAO), entryPoint: 'main' },
    });

    const mEst = mod(SHADER_ESTEIRAS);
    this.pEsteiras = d.createRenderPipeline({
      layout: plr,
      vertex: { module: mEst, entryPoint: 'vs' },
      fragment: { module: mEst, entryPoint: 'fs', targets: alvo },
      primitive: { topology: 'line-list' },
      multisample: ms,
      /* Escreve profundidade? Não: um traço de um pixel que ocultasse a
       * carroceria atrás dele deixaria a superfície salpicada. As esteiras
       * TESTAM profundidade (somem atrás do corpo) mas não a escrevem. */
      depthStencil: { ...prof, depthWriteEnabled: false },
    });

    const mCor = mod(SHADER_CORPO);
    this.pCorpo = d.createRenderPipeline({
      layout: plr,
      vertex: {
        module: mCor, entryPoint: 'vs',
        buffers: [{ arrayStride: 12, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }] }],
      },
      fragment: { module: mCor, entryPoint: 'fs', targets: [{ format: this.formato }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      multisample: ms,
      depthStencil: prof,
    });

    const mPiso = mod(SHADER_PISO);
    /* O piso tem layout próprio: os quatro buffers de todo mundo, mais o
     * mapa de sombra e o amostrador dele. */
    this.layoutPiso = d.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: vis, buffer: { type: 'uniform' } },
        { binding: 1, visibility: vis, buffer: { type: 'read-only-storage' } },
        { binding: 4, visibility: GPUShaderStage.FRAGMENT, texture: {} },
        { binding: 5, visibility: GPUShaderStage.FRAGMENT, sampler: {} },
      ],
    });
    this.pPiso = d.createRenderPipeline({
      layout: d.createPipelineLayout({ bindGroupLayouts: [this.layoutPiso] }),
      vertex: { module: mPiso, entryPoint: 'vs' },
      fragment: { module: mPiso, entryPoint: 'fs', targets: alvo },
      primitive: { topology: 'triangle-list' },
      multisample: ms,
      depthStencil: { ...prof, depthWriteEnabled: false },
    });
    this.amSombra ??= d.createSampler({ magFilter: 'linear', minFilter: 'linear' });
    this._ligarSombra(null);

    const mFundo = mod(SHADER_FUNDO);
    this.pFundo = d.createRenderPipeline({
      layout: plr,
      vertex: { module: mFundo, entryPoint: 'vs' },
      fragment: { module: mFundo, entryPoint: 'fs', targets: [{ format: this.formato }] },
      primitive: { topology: 'triangle-list' },
      multisample: ms,
      /* No plano distante, sem escrever: tudo o que vier depois passa na frente. */
      depthStencil: { ...prof, depthWriteEnabled: false, depthCompare: 'always' },
    });

    const entradas = (parts) => [
      { binding: 0, resource: { buffer: this.uCena } },
      { binding: 1, resource: { buffer: solver.macros } },
      { binding: 2, resource: { buffer: parts } },
      { binding: 3, resource: { buffer: solver.tipo } },
    ];
    this.grupo = d.createBindGroup({ layout: this.layout, entries: entradas(this.bufParts) });
    this.grupoAdv = d.createBindGroup({ layout: this.layoutAdv, entries: entradas(this.bufParts) });
    this.fumaca?.destruir();
    this.fumaca = new VolumeFumaca(d, solver);
    await this.fumaca.preparar(this.uCena, this.formato);
    this.rasantes?.destruir();
    /* Poucos, e menos ainda em domínio pequeno: a faixa é uma DENSIDADE por
     * área de chão, e a mesma contagem que num túnel de 320 células fecha num
     * de 160. */
    this.rasantes = new Rasantes(d, solver, {
      n: solver.nx >= 280 ? 2000 : 1200,
    });
    await this.rasantes.preparar(this.uCena, this.formato, AMOSTRAS);
    this.filetes?.destruir();
    this.filetes = new Filetes(d, solver);
    await this.filetes.preparar(this.uCena, this.formato, AMOSTRAS);
    this.depth = null;            // força recriação e religação da profundidade

    this.grupoCorpo = d.createBindGroup({
      layout: this.layout,
      entries: [
        { binding: 0, resource: { buffer: this.uCena } },
        { binding: 1, resource: { buffer: solver.macros } },
        { binding: 2, resource: { buffer: solver.tipo } },
        { binding: 3, resource: { buffer: solver.tipo } },
      ],
    });
  }

  /**
   * Aponta a câmera para o corpo, e não para o domínio.
   *
   * Com a escala uniforme corrigida o domínio tem 2 unidades de comprimento e
   * um carro tem 0,2 — enquadrar o domínio deixa o objeto de interesse com um
   * décimo da tela. `extentos` vem em células, do prepare.
   */
  enquadrar(extentos, solver) {
    const k = 2 / solver.nx;
    const c = extentos.centro;
    this.camera.alvo = [
      (c[0] - solver.nx / 2) * k,
      (c[1] - solver.ny / 2) * k,
      c[2] * k,
    ];
    const diag = Math.hypot(...extentos.tamanho) * k;
    this.camera.distancia = Math.max(0.5, diag * 1.9);
    /* O que o duplo clique restaura. */
    this.camera.padrao = { alvo: this.camera.alvo.slice(), distancia: this.camera.distancia };
    this.fumaca?.posicionarRake(extentos);
    this.rasantes?.posicionarFaixa(extentos);
    this.filetes?.posicionarRake(extentos);
  }

  /**
   * Sobe o mapa de sombra de contato, calculado da voxelização (sombra.js).
   * `null` volta ao piso sem sombra.
   */
  definirSombra(corpo, grade) {
    this._ligarSombra(corpo ? { dados: mapaDeSombra(corpo, grade), nx: grade.nx, ny: grade.ny } : null);
  }

  _ligarSombra(mapa) {
    const d = this.device;
    this.texSombra?.destroy();
    const w = mapa?.nx ?? 1, h = mapa?.ny ?? 1;
    this.texSombra = d.createTexture({
      size: [w, h], format: 'r8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    d.queue.writeTexture({ texture: this.texSombra }, mapa?.dados ?? new Uint8Array(1),
      { bytesPerRow: w, rowsPerImage: h }, [w, h]);
    this.grupoPiso = d.createBindGroup({
      layout: this.layoutPiso,
      entries: [
        { binding: 0, resource: { buffer: this.uCena } },
        { binding: 1, resource: { buffer: this.solver.macros } },
        { binding: 4, resource: this.texSombra.createView() },
        { binding: 5, resource: this.amSombra },
      ],
    });
  }

  /** Sobe a malha do corpo (posições no espaço do lattice). */
  definirMalha(positions, indices) {
    const d = this.device;
    this.vbo?.destroy(); this.ibo?.destroy();
    if (!positions || !indices?.length) { this.vbo = null; this.nIndices = 0; return; }

    this.vbo = d.createBuffer({
      size: positions.byteLength, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    d.queue.writeBuffer(this.vbo, 0, positions);

    /* Uint32 sempre: uma malha de F1 passa dos 65 536 vértices com folga, e
     * cair para Uint16 silenciosamente embaralharia os triângulos. */
    const ind = indices instanceof Uint32Array ? indices : new Uint32Array(indices);
    this.ibo = d.createBuffer({
      size: ind.byteLength, usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
    });
    d.queue.writeBuffer(this.ibo, 0, ind);
    this.nIndices = ind.length;
  }

  _redimensionar() {
    /*
     * O teto do dpr é mais baixo em tela pequena. Um telefone anuncia dpr 3, e
     * o ray-march da fumaça custa por PIXEL: em 390x780 CSS, dpr 3 são 2,7
     * milhões de pixels ray-marchados por quadro numa GPU móvel, contra 0,9
     * milhão em dpr 1,75 — três vezes o custo para uma diferença que essa
     * densidade não mostra. O corte é pela MENOR dimensão em CSS px, que é o
     * que diz "isto é um telefone" (e pega o retrato e a paisagem do mesmo
     * jeito); o dpr não diz, porque num notebook retina ele também é 2.
     */
    const compacto = Math.min(window.innerWidth, window.innerHeight) <= 480;
    const dpr = Math.min(window.devicePixelRatio || 1, compacto ? 1.75 : 2);
    const w = Math.max(1, Math.round(this.canvas.clientWidth * dpr));
    const h = Math.max(1, Math.round(this.canvas.clientHeight * dpr));
    if (this.canvas.width === w && this.canvas.height === h && this.depth) return;
    this.canvas.width = w; this.canvas.height = h;
    this.depth?.destroy();
    /* O alvo de cor multiamostrado: o passe opaco desenha nele e resolve na
     * textura do canvas. A profundidade tem as mesmas amostras. */
    this.corMS?.destroy();
    this.corMS = this.device.createTexture({
      size: [w, h], format: this.formato, sampleCount: AMOSTRAS,
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });
    this.vistaCorMS = this.corMS.createView();
    this.depth = this.device.createTexture({
      size: [w, h], format: 'depth24plus', sampleCount: AMOSTRAS,
      /* TEXTURE_BINDING além de RENDER_ATTACHMENT: o ray-march da fumaça lê
         esta profundidade para parar na geometria opaca. Sem isso a fumaça
         atravessa o carro. */
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.vistaDepth = this.depth.createView();
    this.fumaca?.ligarProfundidade(this.vistaDepth);
  }

  /** A faixa da escala do Cp em uso: a medida pelo app, com o contraste. */
  faixaCp() { return faixaComGanho(this.opcoes.faixaCp, this.opcoes.ganhoCp); }

  desenhar({ uRef }) {
    if (!this.solver || !this.uCena) return;
    this._redimensionar();
    const s = this.solver;
    const d = this.device;
    this.quadro++;

    const vp = this.camera.matriz(this.canvas.width / this.canvas.height);
    const f = this.fumaca;

    /*
     * ─── O RELÓGIO
     *
     * Uma taxa só, e todas as camadas de movimento penduradas nela: as
     * rasantes, a fumaça e a grade do piso. Duas taxas seriam duas velocidades
     * na mesma imagem, e o olho pega isso na hora — a faixa de ar deslizando
     * sobre um asfalto que anda em outro ritmo é exatamente o que a esteira
     * rolante existe para não acontecer.
     *
     * A taxa é uma FRAÇÃO DO TEMPO REAL, e é isso que faz o controle de
     * velocidade ser sentido. u_lb vale 0,05 a 5 m/s e a 90 m/s — mudar os
     * metros por segundo não mexe no campo de lattice, mexe em quanto tempo
     * FÍSICO vale um passo (units.js: dt = u_lb·dx/U). Uma taxa fixa em células
     * por quadro, que foi a primeira tentativa, produz portanto a mesma imagem
     * nas duas pontas do controle — o túnel a 90 m/s parecia idêntico ao de 5.
     * Reproduzir tempo físico a ritmo constante põe o deslocamento na tela
     * proporcional aos metros por segundo, que é o que se quer sentir.
     *
     * `passosPorSegundo` é escrito pelo app a partir de units (ver RELOGIO no
     * index) e vale zero até haver escoamento configurado.
     *
     * O passo é medido em tempo de PARADE e não contado em quadros: a 144 Hz um
     * incremento por quadro andaria duas vezes mais rápido que a 72, e a mesma
     * corrida pareceria ter velocidades diferentes em máquinas diferentes. O
     * grampo cobre o outro extremo — depois de uma pausa longa do navegador, um
     * salto de meio segundo teleportaria as partículas para o meio do carro.
     */
    const agora = performance.now();
    const dtParede = Math.min(
      Math.max((agora - (this._ultimoQuadro ?? agora)) / 1000, 1 / 240), 1 / 24);
    this._ultimoQuadro = agora;

    const dtVisual = (this.opcoes.passosPorSegundo ?? 0) * dtParede;
    /* Subpassos para o pedaço de Euler ficar perto de uma célula e meia, custe
     * o túnel 5 m/s ou 90 — abaixo disso não se ganha nada e acima o traço
     * corta as curvas pela corda. */
    const celulas = dtVisual * uRef;
    const subpassos = Math.max(1, Math.min(8, Math.ceil(celulas / 1.5)));

    this.deslocPiso = (this.deslocPiso + (this.opcoes.uCinto ?? 0) * dtVisual) % 16;

    const buf = new ArrayBuffer(CENA_BYTES);
    new Float32Array(buf, 0, 16).set(vp);
    new Float32Array(buf, 64, 16).set(inversa(vp));
    new Uint32Array(buf, 128, 4).set([s.nx, s.ny, s.nz, 0]);
    new Float32Array(buf, 144, 4).set([1/s.nx, 1/s.ny, 1/s.nz, uRef]);
    new Float32Array(buf, 160, 4).set([
      this.opcoes.cp ? 1 : 0, this.opcoes.ganhoCp, this.quadro % 4096,
      this.deslocPiso]);
    new Float32Array(buf, 176, 4).set([...this.camera.olho, 1]);
    new Float32Array(buf, 192, 4).set(f
      ? [f.params.densidade, f.params.g, f.params.passos, f.params.passosLuz]
      : [0, 0, 1, 1]);
    const fx = this.faixaCp();
    new Float32Array(buf, 208, 4).set([dtVisual, subpassos, fx[0], fx[1]]);
    d.queue.writeBuffer(this.uCena, 0, buf);

    const enc = d.createCommandEncoder();

    if (this.opcoes.esteiras) {
      const cp = enc.beginComputePass();
      cp.setPipeline(this.pAdv);
      cp.setBindGroup(0, this.grupoAdv);
      cp.dispatchWorkgroups(Math.ceil(this.nParticulas / 64));
      cp.end();
    }
    /* Tamanho de um pixel em unidades de mundo a uma unidade da câmera:
     * 2·tan(fov/2)/altura. É o que a fita precisa para não ficar sub-pixel
     * ao longe, e só aqui se sabe o fov (mat4) e a altura do canvas. */
    const mundoPorPixel = 2 * Math.tan(0.85 / 2) / this.canvas.height;
    if (this.opcoes.rasantes && this.rasantes) {
      this.rasantes.avancar(enc, {
        mundoPorPixel,
        distanciaCamera: this.camera.distancia,
      });
    }
    if (this.opcoes.filetes && this.filetes && dtVisual > 0) {
      this.filetes.avancar(enc, { mundoPorPixel });
    }
    if (this.opcoes.fumaca && f) {
      /* A fumaça no mesmo relógio. Ela acumula e dispara passos grandes (ver
       * avancar() lá), então o que muda aqui é só o tamanho do que ela
       * acumula — e as contas do pulso passam a se afastar quando o túnel
       * sopra mais forte, que é a leitura por tempo de voo que o rake promete. */
      if (dtVisual > 0) f.params.dt = dtVisual;
      f.avancar(enc);
    }

    /*
     * DOIS PASSES. O opaco primeiro, escrevendo profundidade; a fumaça depois,
     * LENDO essa profundidade para saber onde parar.
     *
     * Não dá para fazer num passe só: um attachment de profundidade não pode
     * ser alvo de render e textura amostrada ao mesmo tempo, e a fumaça precisa
     * justamente da profundidade da geometria que acabou de ser desenhada para
     * não atravessá-la.
     */
    const vista = this.ctx.getCurrentTexture().createView();

    const rp = enc.beginRenderPass({
      colorAttachments: [{
        view: this.vistaCorMS, resolveTarget: vista,
        clearValue: { r: 0.043, g: 0.051, b: 0.067, a: 1 },
        /* O que fica é a imagem resolvida; as amostras não servem a mais nada. */
        loadOp: 'clear', storeOp: 'discard',
      }],
      depthStencilAttachment: {
        view: this.vistaDepth,
        depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'store',
      },
    });

    rp.setPipeline(this.pFundo);
    rp.setBindGroup(0, this.grupo);
    rp.draw(3);

    rp.setPipeline(this.pPiso);
    rp.setBindGroup(0, this.grupoPiso);
    rp.draw(6);

    if (this.opcoes.corpo && this.vbo && this.nIndices) {
      rp.setPipeline(this.pCorpo);
      rp.setBindGroup(0, this.grupoCorpo);
      rp.setVertexBuffer(0, this.vbo);
      rp.setIndexBuffer(this.ibo, 'uint32');
      rp.drawIndexed(this.nIndices);
    }

    if (this.opcoes.esteiras) {
      rp.setPipeline(this.pEsteiras);
      rp.setBindGroup(0, this.grupo);
      rp.draw(2, this.nParticulas);
    }
    /* Por último no passe opaco: são aditivas, e somar por cima do que já foi
     * escrito é o resultado certo independente da ordem entre elas. */
    if (this.opcoes.rasantes) this.rasantes?.desenhar(rp);
    if (this.opcoes.filetes) this.filetes?.desenhar(rp);
    rp.end();

    if (this.opcoes.fumaca && f) {
      const rf = enc.beginRenderPass({
        colorAttachments: [{
          view: vista, loadOp: 'load', storeOp: 'store',
        }],
      });
      f.desenhar(rf);
      rf.end();
    }

    d.queue.submit([enc.finish()]);
  }
}

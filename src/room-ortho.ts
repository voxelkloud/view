/**
 * As ORTOFOTOS DE PAREDE de um cômodo, vestidas sobre o modelo 3D.
 *
 * O app iOS fotografa as paredes internas e devolve, por parede, uma ortofoto
 * retificada: uma imagem plana, já sem perspetiva, em escala métrica conhecida.
 * O que falta é pendurá-la no lugar certo do GLB — e "o lugar certo" é a única
 * parte disto que erra EM SILÊNCIO. Uma parede lisa fotografada de frente
 * continua a parecer uma parede lisa quando a textura entra espelhada, ou de
 * cabeça para baixo, ou na parede oposta do cômodo. Não há artefacto visual que
 * denuncie o erro: só alguém que conheça aquele cômodo repara que a tomada
 * mudou de lado.
 *
 * É por isso que a matemática está numa função PURA aqui, com o teste ao lado,
 * e não espalhada dentro de um `useEffect` de React onde só um browser a
 * exercita. {@link wallQuadInModel} não toca no three; {@link loadRoomOrthoLayer}
 * é a casca que constrói a malha com o resultado dela.
 *
 * ---- os dois referenciais ----
 *
 * PACOTE: o referencial em que o app escreve os retângulos das paredes.
 * `up = (0,1,0)` (Y para cima, convenção de quem vem do ARKit). A normal de uma
 * parede, apontando para DENTRO do cômodo, é `cross(right, up)`.
 *
 * MODELO: o referencial do GLB de paredes e lajes, metros, Z para cima — o
 * mesmo espaço em que `loadModelLayer` devolve a geometria.
 *
 * `packageToModel` é a 4x4 coluna-maior (convenção glTF) que leva um ponto de um
 * para o outro. A matriz que o conversor de croqui emite é
 * `[1,0,0,0, 0,0,1,0, 0,-1,0,0, ox,-oz,elev,1]`: `x→x`, `y(altura)→z`, `z→-y`.
 */

import {
  FrontSide,
  Group,
  Mesh,
  MeshBasicMaterial,
  PlaneGeometry,
  SRGBColorSpace,
  Texture,
} from "three";

/** `up` no referencial do PACOTE. Constante do contrato, não um palpite. */
export const PACKAGE_UP: readonly [number, number, number] = [0, 1, 0];

/**
 * Quanto o quad se afasta da parede, para DENTRO do cômodo, em metros.
 *
 * O `rect` vem no plano do ACABAMENTO, que é exatamente onde a face interna da
 * parede do GLB está. Dois planos coincidentes dão o listrado clássico de
 * z-fighting, que numa parede fotografada se lê como a foto a piscar. O
 * `polygonOffset` do three não resolve aqui: o `OverlayRenderer` escreve o
 * próprio WGSL e nunca lê essa flag — a única correção que chega ao pixel é
 * mover a geometria.
 *
 * 2 mm: menos do que a espessura de uma camada de tinta (logo não mede errado
 * nada que se possa medir na foto) e muito mais do que a resolução do
 * depth buffer na escala de um cômodo.
 */
export const DEFAULT_ORTHO_INSET_M = 0.002;

/**
 * Quanto `right` pode fugir da horizontal no referencial do PACOTE, em cosseno
 * do ângulo com `up`.
 *
 * Existe porque a alternativa é pior: com um `right` inclinado, `cross(right,
 * up)` encurta e a base (right, up, normal) deixa de ser ortogonal — a textura
 * sai CISALHADA, e cisalhamento de um grau numa parede lisa não se vê. 0.02 é
 * ~1,1°, folga para ruído de vírgula flutuante do retificador e nada mais; o
 * resíduo dentro dessa folga é removido por Gram-Schmidt em vez de aceito.
 */
const MAX_RIGHT_TILT = 0.02;

/** Abaixo disto um vetor não tem direção: normalizar produziria NaN. */
const EPS = 1e-9;

/** O retângulo de uma parede, NO REFERENCIAL DO PACOTE. */
export interface WallRect {
  /** O canto INFERIOR ESQUERDO da parede, visto de DENTRO do cômodo. */
  readonly origin: readonly [number, number, number];
  /** Unitário, horizontal, ao longo da parede, para a direita de quem está dentro. */
  readonly right: readonly [number, number, number];
  readonly widthM: number;
  readonly heightM: number;
}

/**
 * Onde o quad de uma parede fica, NO REFERENCIAL DO MODELO.
 *
 * Os três eixos saem juntos com o quaternion de propósito: o quaternion é o que
 * o three consome, e os eixos são o que um teste consegue afirmar sem ter de
 * desfazer uma rotação primeiro. É a diferença entre um teste que falha a
 * apontar "a normal aponta para fora do cômodo" e um que falha a dizer
 * "esperava 0.7071, recebi -0.7071".
 */
export interface WallQuad {
  /** O centro do retângulo. */
  readonly centre: readonly [number, number, number];
  /** Horizontal ao longo da parede — o +X local do plano. */
  readonly right: readonly [number, number, number];
  /** Para cima na parede — o +Y local do plano. */
  readonly up: readonly [number, number, number];
  /** Para DENTRO do cômodo — o +Z local do plano, que é a face que se vê. */
  readonly normal: readonly [number, number, number];
  /** `[x, y, z, w]`, a ordem do `THREE.Quaternion`. */
  readonly quaternion: readonly [number, number, number, number];
  /** Largura e altura JÁ no referencial do modelo — ver o comentário da escala. */
  readonly widthM: number;
  readonly heightM: number;
}

const cross = (
  a: readonly [number, number, number],
  b: readonly [number, number, number],
): [number, number, number] => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
];

const dot = (
  a: readonly [number, number, number],
  b: readonly [number, number, number],
): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

const length = (v: readonly [number, number, number]): number => Math.hypot(v[0], v[1], v[2]);

/** `undefined` em vez de um vetor de NaN: quem chama tem de decidir o que fazer. */
function normalise(v: readonly [number, number, number]): [number, number, number] | undefined {
  const n = length(v);
  if (!(n > EPS)) return undefined;
  return [v[0] / n, v[1] / n, v[2] / n];
}

/** Só a parte 3x3 de uma coluna-maior: uma DIREÇÃO não leva translação. */
function rotateByMatrix(
  m: readonly number[],
  v: readonly [number, number, number],
): [number, number, number] {
  return [
    m[0]! * v[0] + m[4]! * v[1] + m[8]! * v[2],
    m[1]! * v[0] + m[5]! * v[1] + m[9]! * v[2],
    m[2]! * v[0] + m[6]! * v[1] + m[10]! * v[2],
  ];
}

/** A 4x4 inteira, com translação: um PONTO leva. */
function transformPoint(
  m: readonly number[],
  v: readonly [number, number, number],
): [number, number, number] {
  return [
    m[0]! * v[0] + m[4]! * v[1] + m[8]! * v[2] + m[12]!,
    m[1]! * v[0] + m[5]! * v[1] + m[9]! * v[2] + m[13]!,
    m[2]! * v[0] + m[6]! * v[1] + m[10]! * v[2] + m[14]!,
  ];
}

/**
 * O quaternion de uma base ortonormal dada pelas suas COLUNAS.
 *
 * A mesma decomposição que `THREE.Quaternion.setFromRotationMatrix`, reescrita
 * aqui para a função de cima não precisar do three — e escolhendo sempre o ramo
 * com o maior denominador, que é o que impede a divisão por ~0 nas rotações de
 * 180°, onde o traço vai a -1. Um `atan2` ingénuo devolveria NaN exatamente nas
 * duas paredes opostas de um cômodo retangular.
 */
function quaternionFromBasis(
  r: readonly [number, number, number],
  u: readonly [number, number, number],
  n: readonly [number, number, number],
): [number, number, number, number] {
  const m00 = r[0], m10 = r[1], m20 = r[2];
  const m01 = u[0], m11 = u[1], m21 = u[2];
  const m02 = n[0], m12 = n[1], m22 = n[2];
  const trace = m00 + m11 + m22;
  if (trace > 0) {
    const s = 0.5 / Math.sqrt(trace + 1);
    return [(m21 - m12) * s, (m02 - m20) * s, (m10 - m01) * s, 0.25 / s];
  }
  if (m00 > m11 && m00 > m22) {
    const s = 2 * Math.sqrt(1 + m00 - m11 - m22);
    return [0.25 * s, (m01 + m10) / s, (m02 + m20) / s, (m21 - m12) / s];
  }
  if (m11 > m22) {
    const s = 2 * Math.sqrt(1 + m11 - m00 - m22);
    return [(m01 + m10) / s, 0.25 * s, (m12 + m21) / s, (m02 - m20) / s];
  }
  const s = 2 * Math.sqrt(1 + m22 - m00 - m11);
  return [(m02 + m20) / s, (m12 + m21) / s, 0.25 * s, (m10 - m01) / s];
}

const finite = (v: readonly number[]): boolean => v.every((n) => Number.isFinite(n));

/**
 * Onde o quad de UMA parede fica no referencial do MODELO. Pura, sem three.
 *
 * `undefined` — e nunca um quad com NaN — para tudo o que não dá um retângulo
 * honesto: matriz do tamanho errado, número não finito, largura ou altura nula,
 * `right` sem direção, `right` que não é horizontal no pacote, e a matriz que
 * ESPELHA. Um quad com NaN não desaparece: o three põe-no na origem com a caixa
 * envolvente inválida, o enquadramento automático da câmera passa a apontar
 * para o nada, e o sintoma que chega é "o visualizador abriu vazio" — a
 * milhares de linhas de distância de onde está a causa.
 *
 * SOBRE O ESPELHO, que é a razão de este código existir: a normal é
 * `cross(right, up)` e nunca `cross(up, right)`. As duas ordens são igualmente
 * plausíveis a ler, dão vetores opostos, e a consequência de trocá-las é uma
 * textura espelhada — invisível numa parede lisa. A verificação de
 * dextrogiria abaixo é a mesma preocupação um nível acima: se
 * `packageToModel` tiver determinante negativo (uma troca de mão entre os dois
 * referenciais), a base (right, up, normal) deixa de ser uma rotação, o
 * quaternion extraído dela é lixo plausível, e a foto entra espelhada outra vez
 * — agora sem nenhum `cross` errado onde apontar o dedo. Recusar é a única
 * resposta que não mente.
 *
 * SOBRE A ESCALA: os dois referenciais são métricos, logo `packageToModel`
 * devia ser rígida e a escala medida abaixo devia ser 1. Medi-la de qualquer
 * forma custa duas raízes quadradas e é o que salva o caso em que o pacote vem
 * em milímetros: a foto sai do tamanho da parede em vez de mil vezes maior do
 * que o prédio. SUPOSIÇÃO ASSUMIDA: a escala é lida por eixo (`right` e `up`
 * separados), porque uma ortofoto retificada pode ter proporção diferente da do
 * retângulo e é o retângulo que manda.
 */
export function wallQuadInModel(
  packageToModel: readonly number[],
  rect: WallRect,
): WallQuad | undefined {
  if (packageToModel.length !== 16 || !finite(packageToModel)) return undefined;
  if (rect.origin.length !== 3 || rect.right.length !== 3) return undefined;
  if (!finite(rect.origin) || !finite(rect.right)) return undefined;
  if (!Number.isFinite(rect.widthM) || !Number.isFinite(rect.heightM)) return undefined;
  if (!(rect.widthM > EPS) || !(rect.heightM > EPS)) return undefined;

  const up = PACKAGE_UP as [number, number, number];
  const rightRaw = normalise(rect.right as [number, number, number]);
  // `right` nulo: uma parede de largura zero que o retificador não descartou.
  if (rightRaw === undefined) return undefined;

  // O contrato promete `right` horizontal. Dentro da folga, Gram-Schmidt tira o
  // resíduo e a base sai exatamente ortonormal; fora dela, o pacote está a usar
  // outra convenção e não há nada de seguro a desenhar.
  const tilt = dot(rightRaw, up);
  if (Math.abs(tilt) > MAX_RIGHT_TILT) return undefined;
  const rightPkg = normalise([
    rightRaw[0] - up[0] * tilt,
    rightRaw[1] - up[1] * tilt,
    rightRaw[2] - up[2] * tilt,
  ]);
  if (rightPkg === undefined) return undefined;

  // A ORDEM. `cross(right, up)` aponta para dentro do cômodo; `cross(up,
  // right)` aponta para o vizinho. Ver o cabeçalho.
  const normalPkg = cross(rightPkg, up);

  // O centro, e não a origem: é o que o `PlaneGeometry` do three quer, porque um
  // plano dele é centrado no próprio nó.
  const centrePkg: [number, number, number] = [
    rect.origin[0] + rightPkg[0] * (rect.widthM / 2) + up[0] * (rect.heightM / 2),
    rect.origin[1] + rightPkg[1] * (rect.widthM / 2) + up[1] * (rect.heightM / 2),
    rect.origin[2] + rightPkg[2] * (rect.widthM / 2) + up[2] * (rect.heightM / 2),
  ];

  const centre = transformPoint(packageToModel, centrePkg);
  const rightM = rotateByMatrix(packageToModel, rightPkg);
  const upM = rotateByMatrix(packageToModel, up);
  const normalM = rotateByMatrix(packageToModel, normalPkg);

  const sx = length(rightM);
  const sy = length(upM);
  const right = normalise(rightM);
  const upOut = normalise(upM);
  const normalTransformed = normalise(normalM);
  // Uma matriz que colapsa um dos eixos (escala 0 numa coluna): sem isto o
  // quaternion sai de uma base degenerada, que é o caminho mais rápido para NaN.
  if (right === undefined || upOut === undefined || normalTransformed === undefined) {
    return undefined;
  }
  // Depois de levada pela matriz, a base pode ter perdido a ortogonalidade se
  // houver cisalhamento nela. Um quaternion só existe para uma base ortonormal.
  if (Math.abs(dot(right, upOut)) > MAX_RIGHT_TILT) return undefined;

  // A normal FINAL vem do produto vetorial dos dois eixos já normalizados, não
  // da normal transformada: assim é ortogonal por construção e o quaternion não
  // herda o resíduo. A normal transformada serve para o que interessa mais —
  // conferir que a matriz não trocou a mão do referencial.
  const normal = cross(right, upOut);
  if (dot(normal, normalTransformed) <= 0) return undefined;

  return {
    centre,
    right,
    up: upOut,
    normal,
    quaternion: quaternionFromBasis(right, upOut, normal),
    widthM: rect.widthM * sx,
    heightM: rect.heightM * sy,
  };
}

// ---- a camada de three ------------------------------------------------------

/** Uma parede do contrato de `GET /api/room-packages/:roomId`. */
export interface RoomOrthoWall {
  readonly id: string;
  readonly label: string | null;
  /**
   * A URL da ortofoto COMO O SERVIDOR A DEU, ex.
   * `/d/room-packages/<roomId>/walls/<parede>/ortho.jpg`.
   *
   * Usada tal e qual. Remontar este caminho no cliente a partir de `orthoKey` e
   * do id do cômodo seria duplicar uma regra de rota que vive no worker, e é
   * assim que um cliente fica a pedir 404 numa versão do servidor que mudou o
   * prefixo. O `roomId` é um UUID em MAIÚSCULAS com hífens, e uma remontagem
   * ingénua que o normalizasse falharia só nesse detalhe.
   */
  readonly orthoUrl: string;
  /**
   * A chave de armazenamento da ortofoto, quando o servidor a manda.
   *
   * NÃO é para construir URL nenhuma — ver {@link RoomOrthoWall.orthoUrl}.
   * Serve para identificar o objeto em logs e ao comparar dois pacotes.
   */
  readonly orthoKey?: string;
  readonly rect: WallRect;
}

/** Um cômodo do contrato de `GET /api/room-packages/:roomId`. */
export interface RoomOrtho {
  readonly id: string;
  readonly name: string;
  /**
   * A 4x4 coluna-maior pacote→modelo, ou `null` em pacotes antigos.
   *
   * `null` não é erro: é um cômodo capturado antes de o app passar a gravar a
   * transformação. Sem ela não há sítio nenhum onde pôr a foto, e ADIVINHAR
   * (identidade, por exemplo) põe o cômodo inteiro na origem do modelo, o que
   * se lê como um bug de alinhamento em vez de um pacote incompleto.
   */
  readonly packageToModel: readonly number[] | null;
  readonly walls: readonly RoomOrthoWall[];
}

/** Uma parede que não entrou, e porquê. `wallId` a `null` = o cômodo inteiro. */
export interface RoomOrthoSkip {
  readonly wallId: string | null;
  readonly reason: string;
}

export interface RoomOrthoLayer {
  /** O que se põe na cena — ver a nota sobre o referencial em {@link loadRoomOrthoLayer}. */
  readonly group: Group;
  /** Quantas paredes ficaram mesmo desenhadas. */
  readonly drawn: number;
  /** As que não ficaram. Nunca lançado: uma parede falhada não derruba as outras. */
  readonly skipped: readonly RoomOrthoSkip[];
  dispose(): void;
}

export interface RoomOrthoOptions {
  /** Cancelar os `fetch` em curso quando o visualizador desmonta. */
  readonly signal?: AbortSignal;
  /** Substituível para testar sem rede. Por omissão, {@link fetchOrthoBitmap}. */
  readonly fetchImage?: (url: string, signal?: AbortSignal) => Promise<ImageBitmap>;
  /** Ver {@link DEFAULT_ORTHO_INSET_M}. */
  readonly insetM?: number;
}

/**
 * Uma ortofoto decodificada, pronta para subir para a GPU.
 *
 * `createImageBitmap` e não `THREE.TextureLoader`, por três razões concretas:
 *
 *  1. O `TextureLoader` monta um `HTMLImageElement`, que DECODIFICA na thread
 *     principal no momento em que o browser precisa dos pixels. Um cômodo tem
 *     oito paredes e uma ortofoto de parede é um JPEG de vários megapixels:
 *     isso é meio segundo de frames perdidos no meio de uma órbita. O
 *     `createImageBitmap` decodifica fora da thread principal.
 *  2. O erro é diagnosticável. O `onError` do `TextureLoader` entrega um evento
 *     de `<img>` sem status HTTP; aqui um 403 de sessão expirada e um 404 de
 *     pacote sem ortofoto chegam como mensagens diferentes ao `skipped`, e é
 *     essa diferença que diz se o problema é nosso ou do upload.
 *  3. O `OverlayRenderer` do engine sobe a imagem com
 *     `copyExternalImageToTexture`, que aceita `ImageBitmap` diretamente — é o
 *     caminho em que a imagem já está decodificada quando a entregamos.
 *
 * `fetch` sem `credentials` explícito: a URL é da NOSSA origem e o cookie de
 * sessão vai por omissão em same-origin. Forçar `include` aqui só abriria a
 * porta para mandar o cookie para outra origem se um dia a URL virar absoluta.
 */
export async function fetchOrthoBitmap(url: string, signal?: AbortSignal): Promise<ImageBitmap> {
  const res = await fetch(url, signal !== undefined ? { signal } : {});
  if (!res.ok) throw new Error(`HTTP ${res.status} em ${url}`);
  return await createImageBitmap(await res.blob());
}

/**
 * Monta o `Group` com um `Mesh` por parede do cômodo.
 *
 * O REFERENCIAL: o grupo sai em coordenadas do MODELO. Quem o adiciona tem de o
 * pôr sob o mesmo nó que carrega o modelo — não em `view.scene` diretamente, se
 * o modelo estiver colocado (rodado/transladado) por baixo de um pivô. Com o
 * grupo na cena e o modelo num pivô, as fotos ficam num canto do levantamento e
 * o modelo noutro, sem erro nenhum a dizer porquê.
 *
 * NUNCA LANÇA por causa de uma parede. Uma ortofoto que falhou a descarregar
 * salta e vai para `skipped`; as outras sete continuam a desenhar. A alternativa
 * — um `Promise.all` que rejeita — transformava um 404 numa parede em "o cômodo
 * inteiro não apareceu", que é o pior resultado possível para quem está a usar
 * isto para conferir uma obra.
 */
export async function loadRoomOrthoLayer(
  room: RoomOrtho,
  options: RoomOrthoOptions = {},
): Promise<RoomOrthoLayer> {
  const group = new Group();
  group.name = `room-ortho:${room.id}`;
  const skipped: RoomOrthoSkip[] = [];
  const geometries: PlaneGeometry[] = [];
  const materials: MeshBasicMaterial[] = [];
  const textures: Texture[] = [];

  const dispose = (): void => {
    group.removeFromParent();
    for (const g of geometries) g.dispose();
    for (const m of materials) m.dispose();
    for (const t of textures) t.dispose();
    group.clear();
  };

  if (room.packageToModel === null) {
    skipped.push({
      wallId: null,
      reason:
        `O cômodo "${room.name}" não tem \`packageToModel\`: foi capturado antes de o app ` +
        `gravar a transformação pacote→modelo, e sem ela não se sabe onde no prédio ` +
        `as paredes dele ficam. Recapturar é a única correção.`,
    });
    return { group, drawn: 0, skipped, dispose };
  }
  const packageToModel = room.packageToModel;
  const inset = options.insetM ?? DEFAULT_ORTHO_INSET_M;
  const fetchImage = options.fetchImage ?? fetchOrthoBitmap;

  // A geometria PRIMEIRO, a imagem depois: um retângulo recusado não deve gastar
  // um megabyte de rede para depois se descobrir que não havia onde o pôr.
  const placed: { wall: RoomOrthoWall; quad: WallQuad }[] = [];
  for (const wall of room.walls) {
    const quad = wallQuadInModel(packageToModel, wall.rect);
    if (quad === undefined) {
      skipped.push({
        wallId: wall.id,
        reason: `Retângulo degenerado ou fora da convenção do pacote em ${wall.label ?? wall.id}.`,
      });
      continue;
    }
    placed.push({ wall, quad });
  }

  // Em paralelo, e `allSettled` e não `all`: ver a nota do cabeçalho.
  const images = await Promise.allSettled(
    placed.map((p) => fetchImage(p.wall.orthoUrl, options.signal)),
  );

  let drawn = 0;
  for (const [i, result] of images.entries()) {
    const { wall, quad } = placed[i]!;
    if (result.status === "rejected") {
      const e: unknown = result.reason;
      skipped.push({
        wallId: wall.id,
        reason: `Ortofoto não carregou: ${e instanceof Error ? e.message : String(e)}`,
      });
      continue;
    }

    const geometry = new PlaneGeometry(quad.widthM, quad.heightM);
    // O V INVERTIDO, e isto não é gosto. O `PlaneGeometry` do three põe `v = 1`
    // no topo do plano porque assume o `flipY` de uma textura de `<img>`; o
    // `OverlayRenderer` deste engine sobe a imagem com
    // `copyExternalImageToTexture`, que NÃO inverte nada, logo `v = 0` é a
    // PRIMEIRA LINHA da imagem. Sem esta inversão a ortofoto entra de cabeça
    // para baixo — e numa parede de reboco liso isso passa. É a mesma convenção
    // que `apps/site/src/photo.ts` documenta em `PHOTO_UVS` e que o basemap
    // assume ao mapear o norte de um tile para `v = 0`.
    const uv = geometry.getAttribute("uv");
    for (let k = 0; k < uv.count; k++) uv.setY(k, 1 - uv.getY(k));
    uv.needsUpdate = true;
    geometries.push(geometry);

    const texture = new Texture(result.value as unknown as HTMLImageElement);
    // A ortofoto é uma FOTO: os bytes estão em sRGB. Tratá-los como lineares
    // lava a cor — o reboco branco vira cinzento e a madeira perde a saturação,
    // que é exatamente a diferença que alguém está a tentar avaliar na foto.
    texture.colorSpace = SRGBColorSpace;
    texture.needsUpdate = true;
    textures.push(texture);

    const material = new MeshBasicMaterial({
      map: texture,
      // `FrontSide`, NUNCA `DoubleSide`, e a normal decide. O `OverlayRenderer`
      // desenha com `cullMode: "back"` e nem lê `material.side`: uma parede com
      // a normal invertida simplesmente NÃO APARECE ali. Isso é uma dádiva —
      // "falta uma parede" é um sintoma que se nota, "a parede está espelhada"
      // não é. `DoubleSide` desativaria esse alarme no caminho de reserva
      // (`WebGPURenderer`), e o bug passaria a manifestar-se só em algumas
      // máquinas, que é a pior forma de um bug de referencial viver.
      side: FrontSide,
      // COM teste de profundidade, ao contrário do overlay de foto aérea em
      // `photo-plane.ts`. Ali a foto é uma sobreposição para comparar; aqui é a
      // SUPERFÍCIE da parede. Sem o teste, a foto da parede do fundo desenhava
      // por cima da parede da frente e o cômodo virava do avesso.
      toneMapped: false,
    });
    materials.push(material);

    const mesh = new Mesh(geometry, material);
    mesh.name = `wall-ortho:${wall.id}`;
    // O afastamento vai ao longo da normal, para DENTRO do cômodo — ver
    // {@link DEFAULT_ORTHO_INSET_M}. Com o sinal trocado a foto entrava na
    // parede e o z-fighting voltava, agora do lado de fora.
    mesh.position.set(
      quad.centre[0] + quad.normal[0] * inset,
      quad.centre[1] + quad.normal[1] * inset,
      quad.centre[2] + quad.normal[2] * inset,
    );
    mesh.quaternion.set(
      quad.quaternion[0],
      quad.quaternion[1],
      quad.quaternion[2],
      quad.quaternion[3],
    );
    group.add(mesh);
    drawn++;
  }

  return { group, drawn, skipped, dispose };
}

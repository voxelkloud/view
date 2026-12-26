import { describe, expect, it } from "vitest";
import { Quaternion, Vector3 } from "three";
import {
  DEFAULT_ORTHO_INSET_M,
  PACKAGE_UP,
  loadRoomOrthoLayer,
  wallQuadInModel,
} from "./room-ortho.js";
import type { RoomOrtho, WallRect } from "./room-ortho.js";

type V3 = [number, number, number];

/** Coluna-maior, como o glTF e o three querem. */
const IDENTITY: readonly number[] = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];

/**
 * A matriz REAL que o conversor de croqui emite: `x→x`, `y(altura)→z`, `z→-y`.
 *
 * É a única troca de referencial que corre em produção, e é onde um eixo
 * trocado deita as paredes. Parametrizada na origem e na cota porque é assim que
 * ela chega — um cômodo no piso 3 tem `elev` de vários metros, e um bug de
 * translação que só aparece fora da origem passa num teste feito em (0,0,0).
 */
const croquiToModel = (ox = 0, oz = 0, elev = 0): readonly number[] => [
  1, 0, 0, 0,
  0, 0, 1, 0,
  0, -1, 0, 0,
  ox, -oz, elev, 1,
];

const rect = (origin: V3, right: V3, widthM: number, heightM: number): WallRect => ({
  origin,
  right,
  widthM,
  heightM,
});

const close = (got: readonly number[], want: readonly number[], digits = 10): void => {
  expect(got.length).toBe(want.length);
  for (const [i, v] of want.entries()) expect(got[i]!).toBeCloseTo(v, digits);
};

describe("wallQuadInModel — com a matriz IDENTIDADE", () => {
  // Sem troca de referencial o resultado é legível de cabeça, e é isso que faz
  // deste o caso que ancora todos os outros: se ele estiver errado, os números
  // dos casos rodados não querem dizer nada.
  const q = wallQuadInModel(IDENTITY, rect([0, 0, 0], [1, 0, 0], 4, 2.5))!;

  it("põe o centro a meia largura e meia altura da origem", () => {
    expect(q).toBeDefined();
    close(q.centre, [2, 1.25, 0]);
  });

  it("devolve os três eixos do pacote sem os tocar", () => {
    close(q.right, [1, 0, 0]);
    close(q.up, [...PACKAGE_UP]);
    // `cross([1,0,0], [0,1,0]) = [0,0,1]`. Com a ordem trocada daria [0,0,-1],
    // e é exactamente esse sinal que este teste existe para prender.
    close(q.normal, [0, 0, 1]);
  });

  it("mantém o tamanho, porque a identidade não tem escala", () => {
    expect(q.widthM).toBeCloseTo(4, 10);
    expect(q.heightM).toBeCloseTo(2.5, 10);
  });

  it("dá o quaternion identidade, porque a base já é a canónica", () => {
    close(q.quaternion, [0, 0, 0, 1]);
  });
});

describe("wallQuadInModel — com a matriz croqui→modelo", () => {
  it("mantém uma parede de 4 m EM PÉ: a altura vira o eixo Z do modelo", () => {
    const q = wallQuadInModel(croquiToModel(), rect([0, 0, 0], [1, 0, 0], 3, 4))!;
    expect(q).toBeDefined();
    // `up` do pacote é (0,1,0); a matriz leva y→z. Se saísse (0,1,0) ou
    // (0,-1,0), a parede estava deitada no chão — o sintoma clássico de trocar
    // as colunas 1 e 2 de uma matriz coluna-maior com uma linha-maior.
    close(q.up, [0, 0, 1]);
    expect(q.heightM).toBeCloseTo(4, 10);
    // O centro sobe metade da altura EM Z, não em Y.
    close(q.centre, [1.5, 0, 2]);
  });

  it("mantém a normal HORIZONTAL no modelo", () => {
    for (const right of [[1, 0, 0], [0, 0, 1], [-1, 0, 0], [0, 0, -1]] as V3[]) {
      const q = wallQuadInModel(croquiToModel(), rect([0, 0, 0], right, 3, 2.6))!;
      expect(q).toBeDefined();
      // Z do modelo é a vertical: uma parede tem de ter normal sem componente
      // vertical nenhuma. Qualquer valor aqui significa que a foto ficou
      // inclinada, e uma foto inclinada de 10° numa parede lisa não se nota.
      expect(q.normal[2]).toBeCloseTo(0, 10);
      expect(Math.hypot(...q.normal)).toBeCloseTo(1, 10);
    }
  });

  it("aplica a translação da matriz, inclusive a cota do piso", () => {
    // O piso 3 a 8,4 m, com o croqui deslocado — o caso em que um bug de
    // translação deixa de se esconder atrás da origem.
    const q = wallQuadInModel(croquiToModel(12, 5, 8.4), rect([1, 0, 2], [1, 0, 0], 2, 3))!;
    // x: 12 + (1 + 1) = 14. y: -5 - 2 = -7 (z do pacote vai para -y).
    // z: 8.4 + 1.5 (meia altura). A altura do pacote (y) é que sobe o Z.
    close(q.centre, [14, -7, 9.9]);
  });

  it("é uma rotação de verdade: os eixos ficam ortonormais", () => {
    const q = wallQuadInModel(croquiToModel(), rect([0, 0, 0], [0.6, 0, 0.8], 3, 2.6))!;
    const axes = [q.right, q.up, q.normal];
    for (const a of axes) expect(Math.hypot(...a)).toBeCloseTo(1, 10);
    expect(q.right[0] * q.up[0] + q.right[1] * q.up[1] + q.right[2] * q.up[2]).toBeCloseTo(0, 10);
    expect(q.right[0] * q.normal[0] + q.right[1] * q.normal[1] + q.right[2] * q.normal[2])
      .toBeCloseTo(0, 10);
  });
});

/**
 * Um cômodo retangular de `w` x `d`, visto de DENTRO, com as quatro paredes no
 * referencial do PACOTE (planta em XZ, altura em Y).
 *
 * A origem de cada `rect` é o canto inferior ESQUERDO de quem está dentro do
 * cômodo a olhar para aquela parede, e `right` aponta para a direita dessa
 * pessoa. Percorrer o perímetro no sentido em que isso é verdade para as quatro
 * é a única forma de montar este cômodo, e por isso é o teste que apanha um
 * `cross` invertido: com `cross(up, right)` as quatro normais viram-se de uma
 * vez para fora, e a média delas continua a ser zero — só a comparação com o
 * CENTRO denuncia.
 */
function boxRoom(w: number, d: number, h: number): readonly WallRect[] {
  // A regra que sai da própria definição, e vale a pena escrevê-la porque a
  // intuição erra aqui: com o viewer dentro do cômodo a olhar para a parede,
  // `right × up` é o vetor que aponta PARA O VIEWER, ou seja para dentro. Logo
  // `right` é a direção em que se ANDA ao percorrer o perímetro, e `origin` é o
  // ponto onde cada aresta começa nesse percurso. Percorrer o perímetro é toda
  // a construção; não há caso a caso a decorar.
  //
  // Conferência de uma delas à mão, para o resto do teste não ficar a depender
  // da regra: parede em z = 0, `right = (1,0,0)`, `up = (0,1,0)`;
  // `cross(right, up) = (0,0,1)`, que é o sentido do interior (z de 0 a d).
  return [
    rect([0, 0, 0], [1, 0, 0], w, h), // parede em z = 0
    rect([w, 0, 0], [0, 0, 1], d, h), // parede em x = w
    rect([w, 0, d], [-1, 0, 0], w, h), // parede em z = d
    rect([0, 0, d], [0, 0, -1], d, h), // parede em x = 0
  ];
}

describe("wallQuadInModel — a normal aponta para DENTRO do cômodo", () => {
  it.each([
    ["identidade", IDENTITY, [2, 1.25, 1.5] as V3],
    // O centro do cômodo levado pela mesma matriz: (2, 1.25, 1.5) com y→z e
    // z→-y dá (2, -1.5, 1.25), mais a translação.
    ["croqui→modelo", croquiToModel(), [2, -1.5, 1.25] as V3],
    ["croqui→modelo deslocada", croquiToModel(-30, 7, 8.4), [-28, -8.5, 9.65] as V3],
  ])("com a matriz %s", (_name, matrix, centre) => {
    const walls = boxRoom(4, 3, 2.5);
    expect(walls).toHaveLength(4);
    for (const r of walls) {
      const q = wallQuadInModel(matrix, r)!;
      expect(q).toBeDefined();
      // Do centro do quad para o centro do cômodo. A normal correcta faz ângulo
      // agudo com essa direção; a invertida faz obtuso. Medido por produto
      // escalar e não por coordenada, para valer em qualquer referencial —
      // incluindo os que a matriz roda.
      const toCentre: V3 = [
        centre[0] - q.centre[0],
        centre[1] - q.centre[1],
        centre[2] - q.centre[2],
      ];
      const d = q.normal[0] * toCentre[0] + q.normal[1] * toCentre[1] + q.normal[2] * toCentre[2];
      expect(d).toBeGreaterThan(0);
    }
  });

  it("e a invertida FALHA este teste — a prova de que ele mede algo", () => {
    // `cross(up, right)` em vez de `cross(right, up)`: o bug que o módulo
    // existe para impedir, simulado aqui negando a normal. Se este teste
    // passasse com as duas, o de cima não estaria a medir nada.
    const centre: V3 = [2, 1.25, 1.5];
    for (const r of boxRoom(4, 3, 2.5)) {
      const q = wallQuadInModel(IDENTITY, r)!;
      const d =
        -q.normal[0] * (centre[0] - q.centre[0]) +
        -q.normal[1] * (centre[1] - q.centre[1]) +
        -q.normal[2] * (centre[2] - q.centre[2]);
      expect(d).toBeLessThan(0);
    }
  });
});

describe("wallQuadInModel — o quaternion e os eixos dizem a mesma coisa", () => {
  it.each([
    ["identidade", IDENTITY],
    ["croqui→modelo", croquiToModel(3, -2, 5.2)],
  ])("a ida e volta pelos eixos canónicos fecha, com %s", (_name, matrix) => {
    for (const r of boxRoom(4, 3, 2.5)) {
      const q = wallQuadInModel(matrix, r)!;
      // Pelo `Quaternion` do three de propósito: é ele que vai consumir estes
      // quatro números em `mesh.quaternion.set(...)`, e o que interessa provar é
      // que a nossa decomposição e a convenção dele concordam. Um teste com a
      // nossa própria rotação provaria apenas que somos consistentes com o
      // nosso próprio erro.
      const rot = new Quaternion(
        q.quaternion[0],
        q.quaternion[1],
        q.quaternion[2],
        q.quaternion[3],
      );
      expect(rot.length()).toBeCloseTo(1, 10);
      // O `PlaneGeometry` do three fica em XY local com a normal em +Z: os três
      // eixos canónicos têm de voltar como (right, up, normal).
      close(new Vector3(1, 0, 0).applyQuaternion(rot).toArray(), [...q.right]);
      close(new Vector3(0, 1, 0).applyQuaternion(rot).toArray(), [...q.up]);
      close(new Vector3(0, 0, 1).applyQuaternion(rot).toArray(), [...q.normal]);
    }
  });

  it("aguenta a rotação de 180°, onde o traço vai a -1", () => {
    // A parede oposta de um cômodo é uma meia-volta em relação à primeira, e é
    // aí que uma decomposição ingénua divide por ~0 e devolve NaN. Sem este
    // caso, metade das paredes de qualquer cômodo estaria por testar.
    const q = wallQuadInModel(IDENTITY, rect([4, 0, 0], [-1, 0, 0], 4, 2.5))!;
    for (const n of q.quaternion) expect(Number.isFinite(n)).toBe(true);
    const rot = new Quaternion(q.quaternion[0], q.quaternion[1], q.quaternion[2], q.quaternion[3]);
    close(new Vector3(0, 0, 1).applyQuaternion(rot).toArray(), [0, 0, -1]);
  });
});

describe("wallQuadInModel — recusa em vez de NaN", () => {
  const bad: readonly [string, readonly number[], WallRect][] = [
    ["largura zero", IDENTITY, rect([0, 0, 0], [1, 0, 0], 0, 2.5)],
    ["altura zero", IDENTITY, rect([0, 0, 0], [1, 0, 0], 4, 0)],
    ["largura negativa", IDENTITY, rect([0, 0, 0], [1, 0, 0], -4, 2.5)],
    ["`right` nulo", IDENTITY, rect([0, 0, 0], [0, 0, 0], 4, 2.5)],
    ["`right` VERTICAL, paralelo a up", IDENTITY, rect([0, 0, 0], [0, 1, 0], 4, 2.5)],
    ["`right` inclinado fora da folga", IDENTITY, rect([0, 0, 0], [0.7, 0.7, 0], 4, 2.5)],
    ["NaN na origem", IDENTITY, rect([NaN, 0, 0], [1, 0, 0], 4, 2.5)],
    ["NaN na largura", IDENTITY, rect([0, 0, 0], [1, 0, 0], NaN, 2.5)],
    ["matriz curta", IDENTITY.slice(0, 12), rect([0, 0, 0], [1, 0, 0], 4, 2.5)],
    [
      "matriz com NaN",
      [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, NaN, 0, 0, 1],
      rect([0, 0, 0], [1, 0, 0], 4, 2.5),
    ],
    [
      "matriz que COLAPSA um eixo (escala 0 em y)",
      [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
      rect([0, 0, 0], [1, 0, 0], 4, 2.5),
    ],
    [
      // Espelho em x: determinante negativo. É a forma mais cruel do bug, porque
      // a base sai "válida" e o quad aparece — espelhado. Ver o comentário de
      // dextrogiria em `wallQuadInModel`.
      "matriz que ESPELHA",
      [-1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
      rect([0, 0, 0], [1, 0, 0], 4, 2.5),
    ],
  ];

  it.each(bad)("recusa %s", (_name, matrix, r) => {
    expect(wallQuadInModel(matrix, r)).toBeUndefined();
  });

  it("nunca deixa escapar um NaN quando aceita", () => {
    // O inverso do teste de cima: uma recusa mal colocada seria inútil se o
    // caminho de sucesso ainda pudesse produzir NaN.
    const q = wallQuadInModel(croquiToModel(1, 2, 3), rect([0.5, 0, -0.5], [0, 0, 1], 3.2, 2.7))!;
    for (const n of [...q.centre, ...q.right, ...q.up, ...q.normal, ...q.quaternion]) {
      expect(Number.isFinite(n)).toBe(true);
    }
  });
});

describe("wallQuadInModel — escala", () => {
  it("leva o tamanho pela escala da matriz, para um pacote em milímetros", () => {
    const mm = [0.001, 0, 0, 0, 0, 0.001, 0, 0, 0, 0, 0.001, 0, 0, 0, 0, 1];
    const q = wallQuadInModel(mm, rect([0, 0, 0], [1, 0, 0], 4000, 2500))!;
    expect(q.widthM).toBeCloseTo(4, 9);
    expect(q.heightM).toBeCloseTo(2.5, 9);
    // E os eixos continuam unitários: a escala foi para o tamanho, não para a
    // rotação. Sem a renormalização, o `mesh.quaternion` levaria 0.001 dentro e
    // o plano encolheria uma segunda vez.
    close(q.right, [1, 0, 0]);
  });
});

// ---- a casca de three ------------------------------------------------------

/** Um bitmap 1x1 que serve de ortofoto: nada aqui olha para os pixels. */
const fakeBitmap = (): ImageBitmap =>
  ({ width: 1, height: 1, close: () => undefined }) as unknown as ImageBitmap;

const roomOf = (packageToModel: readonly number[] | null): RoomOrtho => ({
  id: "29C86446-046F-47F2-A980-4BBEECC47F5A",
  name: "Sala",
  packageToModel,
  walls: boxRoom(4, 3, 2.5).map((r, i) => ({
    id: `w-0${i}`,
    label: `Parede ${i + 1}`,
    orthoUrl: `/d/room-packages/29C86446-046F-47F2-A980-4BBEECC47F5A/walls/w-0${i}/ortho.jpg`,
    rect: r,
  })),
});

describe("loadRoomOrthoLayer", () => {
  it("desenha uma malha por parede, afastada da parede pela normal", async () => {
    const layer = await loadRoomOrthoLayer(roomOf(croquiToModel()), {
      fetchImage: async () => fakeBitmap(),
    });
    expect(layer.drawn).toBe(4);
    expect(layer.skipped).toEqual([]);
    expect(layer.group.children).toHaveLength(4);

    // O afastamento anti-z-fighting é PARA DENTRO, e mede-se contra o plano da
    // parede: a malha tem de estar exactamente um `inset` à frente do `rect`, e
    // do lado do centro do cômodo. Com o sinal trocado ela entrava na parede e o
    // listrado voltava — do lado de fora, onde ninguém olha para o ver.
    const room = roomOf(croquiToModel());
    const centre = new Vector3(2, -1.5, 1.25);
    for (const [i, mesh] of layer.group.children.entries()) {
      const quad = wallQuadInModel(croquiToModel(), room.walls[i]!.rect)!;
      const flush = new Vector3(...quad.centre);
      const normal = new Vector3(...quad.normal);
      expect(mesh.position.distanceTo(flush)).toBeCloseTo(DEFAULT_ORTHO_INSET_M, 10);
      expect(mesh.position.distanceTo(centre)).toBeLessThan(flush.distanceTo(centre));
      // E a malha herdou a orientação do quad, não a identidade.
      close(mesh.quaternion.toArray(), [...quad.quaternion]);
      expect(new Vector3(0, 0, 1).applyQuaternion(mesh.quaternion).dot(normal)).toBeCloseTo(1, 10);
    }
  });

  it("não desenha NADA quando o pacote não tem `packageToModel`, e diz porquê", async () => {
    let fetched = 0;
    const layer = await loadRoomOrthoLayer(roomOf(null), {
      fetchImage: async () => {
        fetched++;
        return fakeBitmap();
      },
    });
    expect(layer.drawn).toBe(0);
    expect(layer.group.children).toHaveLength(0);
    // E nem gastou rede: sem matriz não há onde pôr a foto, logo baixá-la é
    // desperdício puro num link que já é o gargalo.
    expect(fetched).toBe(0);
    expect(layer.skipped).toHaveLength(1);
    expect(layer.skipped[0]!.wallId).toBeNull();
    expect(layer.skipped[0]!.reason).toContain("packageToModel");
  });

  it("uma ortofoto que falha NÃO derruba as outras", async () => {
    const layer = await loadRoomOrthoLayer(roomOf(IDENTITY), {
      fetchImage: async (url) => {
        if (url.includes("w-01")) throw new Error("HTTP 404");
        return fakeBitmap();
      },
    });
    expect(layer.drawn).toBe(3);
    expect(layer.skipped).toHaveLength(1);
    expect(layer.skipped[0]!.wallId).toBe("w-01");
    expect(layer.skipped[0]!.reason).toContain("404");
  });

  it("salta a parede degenerada sem tentar baixá-la", async () => {
    const room = roomOf(IDENTITY);
    const broken: RoomOrtho = {
      ...room,
      walls: [
        ...room.walls,
        {
          id: "w-zero",
          label: "Parede sem largura",
          orthoUrl: "/d/room-packages/x/walls/w-zero/ortho.jpg",
          rect: rect([0, 0, 0], [0, 0, 0], 0, 2.5),
        },
      ],
    };
    const asked: string[] = [];
    const layer = await loadRoomOrthoLayer(broken, {
      fetchImage: async (url) => {
        asked.push(url);
        return fakeBitmap();
      },
    });
    expect(layer.drawn).toBe(4);
    expect(asked.some((u) => u.includes("w-zero"))).toBe(false);
    expect(layer.skipped.map((s) => s.wallId)).toEqual(["w-zero"]);
  });

  it("usa o `orthoUrl` COMO VEIO, sem remontar o caminho", async () => {
    // O `roomId` é um UUID em MAIÚSCULAS; qualquer normalização do caminho no
    // cliente dá 404 no R2. Este teste é o que impede alguém de "arrumar" isto.
    const asked: string[] = [];
    await loadRoomOrthoLayer(roomOf(IDENTITY), {
      fetchImage: async (url) => {
        asked.push(url);
        return fakeBitmap();
      },
    });
    expect(asked).toEqual(roomOf(IDENTITY).walls.map((w) => w.orthoUrl));
  });

  it("marca a textura como sRGB e devolve o V invertido do engine", async () => {
    const layer = await loadRoomOrthoLayer(roomOf(IDENTITY), {
      fetchImage: async () => fakeBitmap(),
    });
    const mesh = layer.group.children[0] as unknown as {
      material: { map: { colorSpace: string } | null };
      geometry: { getAttribute(n: string): { count: number; getY(i: number): number } };
    };
    expect(mesh.material.map?.colorSpace).toBe("srgb");
    // `copyExternalImageToTexture` não inverte: `v = 0` tem de ser a primeira
    // linha da imagem, logo o topo do plano (o vértice de maior Y) leva v = 0.
    // O `PlaneGeometry` cru daria 1 ali, e a foto entrava de cabeça para baixo.
    const uv = mesh.geometry.getAttribute("uv");
    const vs: number[] = [];
    for (let i = 0; i < uv.count; i++) vs.push(uv.getY(i));
    expect(Math.min(...vs)).toBeCloseTo(0, 10);
    expect(vs[0]).toBeCloseTo(0, 10);
  });

  it("`dispose` tira o grupo da cena e esvazia-o", async () => {
    const layer = await loadRoomOrthoLayer(roomOf(IDENTITY), {
      fetchImage: async () => fakeBitmap(),
    });
    layer.dispose();
    expect(layer.group.children).toHaveLength(0);
    expect(layer.group.parent).toBeNull();
  });
});

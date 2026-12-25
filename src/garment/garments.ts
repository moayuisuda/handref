import type { ShirtBlock } from './shirtPattern';
import type { FabricFinish } from '../render/materials';
import type { Half, UpperFigure } from '../torso/figures';
import type { Quilting } from './cut';

/**
 * 各种衣服的版型与面料：唯一数据源。版型决定衣服的网格（pattern.ts），面料决定布料模拟的参数（ClothSolver.ts）
 * 与渲染的质感（materials.ts）。
 * 长度单位米，高度按人体空间（skeleton.ts，站立时离地的高度）。
 */

export const TOP_KINDS = ['shirt', 'coat', 'down'] as const;
export type TopKind = (typeof TOP_KINDS)[number];
export const BOTTOM_KINDS = ['pleated', 'skirt', 'trousers'] as const;
export type BottomKind = (typeof BOTTOM_KINDS)[number];
/** 上半身、下半身的人台各能穿哪些 */
export interface KindOf {
  upper: TopKind;
  lower: BottomKind;
}
export const KINDS: { [H in Half]: readonly KindOf[H][] } = { upper: TOP_KINDS, lower: BOTTOM_KINDS };
export type GarmentKind = KindOf[Half];
export const GARMENT_KINDS: readonly GarmentKind[] = [...TOP_KINDS, ...BOTTOM_KINDS];

/** 翻领在前中线两侧留出的半角（弧度），衬衫领座上沿与领面共用同一对端点。 */
export const COLLAR_OPENING = 0.12;

/** 机织布的面内刚度（N/m），方向按纸样的横纹、直纹。 */
export interface Weave {
  weft: number;
  warp: number;
  shear: number;
}

export interface Fabric {
  /** 面密度（kg/m²） */
  density: number;
  /** 沿网格边的拉伸柔度（m/N），或按纸样经纬解算的机织布 */
  stretch: number | Weave;
  /** 经向相对纬向的受压柔度倍数。经向顺裁片纵轴，等向面料不区分。 */
  warpCompression?: number;
  /**
   * 抗弯刚度（N·m）：越大越挺括，褶子越大越少。与面密度一起决定面料的「抗弯长度」(刚度 / 单位面积重量)^⅓，
   * 即一条布水平伸出多长才开始垂下：府绸约 3cm，呢料、羽绒服更长
   */
  rigidity: number;
  /** 折痕锐度（0~1）：0 时弯折散成圆滚滚的弧（呢料），1 时面是平的、弯折集中成一道棱（浆过的府绸）；规律见 ClothSolver */
  sharpness: number;
  /**
   * 布料的厚度（米）：与人台、与自身保持的距离，也是翻领的厚度。要大于网格的边跨过手腕时的弦高（约 3mm），否则边的中点会陷进手臂；
   * 羽绒服要大于绗缝的鼓起高度（鼓起只加在显示上，不参与碰撞）
   */
  thickness: number;
  /** 与人台的摩擦系数 */
  friction: number;
  /** 速度阻尼（1/秒） */
  damping: number;
}

/**
 * 皮带（belt.ts）：中线的高度、把布勒到的围度、带身的宽度（米）。上下的布会把它撑开一些，系好后皮带比 girth 长一到两成多。
 * 筒形的衣身总是撑成光滑的圆筒，多出的布只让它更大；被皮带勒住收拢，布才在皮带上下堆出碎褶，往胸前、往下摆散开
 */
export interface BeltSpec {
  height: number;
  girth: number;
  width: number;
  /** 带襻在腰上的位置：从正前方起往人的左侧绕一圈为 1 */
  loops: readonly number[];
}

/** 大衣的带襻：两侧缝、后中 */
const COAT_LOOPS = [0.25, 0.5, 0.75];
/** 西裤的裤袢：前片左右各一、侧缝后、后片、后中 */
const TROUSER_LOOPS = [0.13, 0.29, 0.41, 0.5, 0.59, 0.71, 0.87];

/** 各种衣服共有的 */
interface CommonSpec {
  /** 网格的边长（米）：褶子越细需要越密 */
  cell: number;
  fabric: Fabric;
  /** 羽绒服的绗缝；其他衣服为 null */
  quilting: Quilting | null;
}

/** 袖子 */
export interface SleeveSpec {
  /** 上臂最粗处（离肩关节 10cm）与袖口的半径（成衣尺寸；上臂最粗处约 4.6cm、手腕约 2.6cm） */
  bicep: number;
  end: number;
  /** 袖口的位置：arm 为到手臂的哪里（1 为手肘，2 为手腕，中间按比例），beyond 为再超出多少（米） */
  reach: { arm: number; beyond: number };
  /** 袖头（衬了衬布、扣在手腕上的一段）的宽度，没有袖头为 0 */
  band: number;
  /** 袖长比手臂长出的量：伸直时堆在袖口上方，弯肘时手肘外侧才够长 */
  slack: number;
  /** 袖片下口缝入袖头时收掉的总围量（米） */
  cuffEase: number;
  /**
   * 立裁袖山比外形加高的量（平裁按袖窿配长，填 null）：外形按手臂抬起（版型姿态）时画，加高后袖子像真的衣服一样按手臂更低的位置裁，
   * 手臂抬起来时肩头有多出的布，不会绷在三角肌上
   */
  cap: number | null;
}

/** 上衣 */
export interface TopSpec extends CommonSpec {
  figure: UpperFigure;
  half: 'upper';
  /** 衣身与人台躯干之间的放松量（米）：衣身的外形是躯干、肩的表面向外偏移这么多（与直筒合并，见 drape） */
  ease: number;
  /** 衣身：从胸到下摆的筒形（不随腰收进去，衣服从胸、臀直着垂下来），上端（腋下）与下摆处的半宽、半厚（成衣尺寸） */
  drape: { top: [number, number]; hem: [number, number] };
  /** 衬衫用平面纸样，外套沿人台立裁后按围度切展。 */
  block?: ShirtBlock;
  spread?: { chest: number; hem: number };
  /** 腰上系的皮带；不系为 null */
  belt: BeltSpec | null;
  /** 下摆高度（前后中线处，最低点）与两侧比它高出的量（衬衫的弧形下摆） */
  hem: number;
  hemRise: number;
  /**
   * 袖窿：袖窿底（腋下，侧缝的上端）的高度；肩点（袖窿顶）离中线的距离；袖窿在腋下前后各宽多少（米）。
   * 袖片的袖山由袖窿的形状决定（draft.ts）
   */
  armhole: { depth: number; shoulder: number; width: number };
  /** 前片上沿（肩缝）的前后位置（人体空间的 z）：衬衫的育克从后背翻过肩顶，前肩缝在肩顶之前；没有育克时肩缝在肩顶 */
  shoulder: number;
  /** 育克缝（后片上沿）在躯干坐标图上的高度参数（charts.ts）；没有育克为 null */
  yoke: number | null;
  /**
   * 前中的开合，width 为两层布重叠的宽度（米），以前中线为中心：
   *   - placket：衬衫的两片门襟各自缝在一侧前片上，由纽扣连接。
   *   - zip：羽绒服的拉链挡风片，缝在两侧前片之间。
   *   - lap：左右前片直接交叠，外面只看得到上层的一条边（大衣）。右压左
   */
  closing: { style: 'placket' | 'zip' | 'lap'; width: number };
  /** 缝份上压明线（衬衫、羽绒服）；大衣的缝份分烫、不压明线 */
  topstitch: boolean;
  /** 没有袖子（袖窿就是布边）为 null */
  sleeve: SleeveSpec | null;
  /**
   * 领子：领口在躯干坐标图上的仰角（度，见 charts.ts；越大领口越高，前低后高由人台的形状自然得到）；
   * stand 为领座（衬了衬布、扣在脖子上的一圈）沿脖子的高度，没有领座为 0；
   * fall 为从领座上沿向外翻下来的翻领：宽度与前端领尖再加长的量，没有翻领为 null
   */
  collar: { neckline: number; stand: number; fall: { width: number; point: number } | null };
  /** 前中线上的纽扣个数（门襟扣上）；没有为 0 */
  buttons: number;
}

/** 裤腰、裙腰：上沿的高度（人体空间，站立时离地）、宽度与松量（米）。衬了衬布，扣在腰上不动 */
export interface WaistSpec {
  top: number;
  width: number;
  ease: number;
}


/** 腰头下沿至裙摆的裁片长度，界面以厘米为单位。 */
export const PLEATED_LENGTH = { min: 30, max: 85, step: 1 };

/** 百褶裙：一整幅布，折成一圈顺着同一方向倒的褶，每道折痕熨死 */
export interface PleatedSpec extends CommonSpec {
  half: 'lower';
  style: 'pleated';
  waist: WaistSpec;
  /** 裙长（腰头以下，米） */
  length: number;
  /** 褶的个数；每个褶用多宽的布（展开，米） */
  pleats: number;
  pitch: number;
  /** 裙身往外撑开的角度（弧度）：从腰到胯（腰头下 yoke.depth 米以内）撑得开，往下小一些。撑得越开，露在外面的褶面越宽 */
  yoke: { depth: number; flare: number };
  flare: number;
  /** 折痕不受力时的夹角离展平有多远（弧度）：越接近 π 褶合得越拢 */
  crease: number;
}

/** 长裙：圆裙裁法，从腰到裙摆是一片扇形，多出的布自己垂成一道道大褶 */
export interface FlaredSpec extends CommonSpec {
  half: 'lower';
  style: 'flared';
  waist: WaistSpec;
  length: number;
  /** 整片扇形张开的角度（弧度）：π 为半圆裙，2π 为全圆裙 */
  sweep: number;
}

/** 西裤：前后裤线熨死，裤腿直筒略收 */
export interface TrousersSpec extends CommonSpec {
  half: 'lower';
  style: 'trousers';
  waist: WaistSpec;
  /** 穿在裤袢里的皮带，正对着裤腰：带身的宽度与裤袢的位置（见 BeltSpec） */
  belt: Pick<BeltSpec, 'width' | 'loops'>;
  /** 门襟哪一侧的裤片在外面：1 为人的左侧，−1 为右侧 */
  fly: 1 | -1;
  /** 臀部的松量；横裆比骨盆底再低多少（米） */
  ease: number;
  rise: number;
  /** 裤管各截面的左右半宽、前后半深（成衣尺寸，米） */
  leg: Record<'thigh' | 'knee' | 'hem', readonly [number, number]>;
  /** 裤脚相对踝关节的纵向位置，向下为正（米）。 */
  hem: number;
  crease: number;
}

export type BottomSpec = PleatedSpec | FlaredSpec | TrousersSpec;
export type GarmentSpec = TopSpec | BottomSpec;

/**
 * 面板上可调的面料参数（每件衣服各一份）：
 *   - stiffness 软硬：抗弯刚度相对面料默认值的倍数，按对数调节（软一倍与硬一倍对称），越硬褶子越大越少；
 *   - sharpness 折痕锐度（0~1，见 Fabric）
 */
export interface FabricTuning {
  stiffness: number;
  sharpness: number;
}

export const SHARPNESS_RANGE = { min: 0, max: 1 };
export const STIFFNESS_RANGE = { min: 0.25, max: 4 };

export function defaultTuning(kind: GarmentKind): FabricTuning {
  return { stiffness: 1, sharpness: FABRICS[kind].sharpness };
}

/** 按面板的调节换算出模拟用的面料 */
export function tunedFabric({ fabric }: GarmentSpec, { stiffness, sharpness }: FabricTuning): Fabric {
  return { ...fabric, rigidity: fabric.rigidity * stiffness, sharpness };
}

/** 面料：同一种衣服不论版型都相同 */
const FABRICS: Record<GarmentKind, Fabric> = {
  // 薄而挺的府绸：褶子是少数几道利落的折痕，之间是平整的面
  shirt: { density: 0.13, stretch: { weft: 1600, warp: 2400, shear: 144 }, rigidity: 7.5e-6, sharpness: 0.55, thickness: 0.0035, friction: 0.5, damping: 3 },
  // 羊毛呢加里布：褶子大而圆，但垂得下来
  coat: { density: 0.6, stretch: 1e-7, rigidity: 1.2e-5, sharpness: 0.2, thickness: 0.008, friction: 0.6, damping: 3 },
  // 充了绒的尼龙
  down: { density: 0.35, stretch: 1e-7, rigidity: 1.5e-4, sharpness: 0.2, thickness: 0.016, friction: 0.6, damping: 4 },
  // 混纺斜纹：褶面平整，有分量，走动时一片片摆开
  pleated: { density: 0.22, stretch: 1e-7, rigidity: 2.4e-5, sharpness: 0.5, thickness: 0.0018, friction: 0.3, damping: 2 },
  // 人造丝、薄羊毛：软而垂，褶从腰一直流到裙摆
  skirt: { density: 0.2, stretch: 1e-7, rigidity: 8e-6, sharpness: 0.15, thickness: 0.003, friction: 0.35, damping: 2 },
  // 精纺毛料：沿裤长吸收屈髋时的细褶，横向保留裤管的围度。
  trousers: { density: 0.28, stretch: 1e-7, warpCompression: 12.5, rigidity: 1e-5, sharpness: 0.45, thickness: 0.0025, friction: 0.25, damping: 3 },
};

/** 面料表面的质感 */
export const FINISHES: Record<GarmentKind, FabricFinish> = {
  // 府绸：平滑哑光，绒面光泽很弱，只在轮廓处有一点
  shirt: { roughness: 0.66, sheen: 0.2, sheenRoughness: 0.35, specularIntensity: 0.35, clearcoat: 0, clearcoatRoughness: 0 },
  // 呢料：毛绒表面，几乎没有镜面反射，掠射角处一层宽而柔的绒光
  coat: { roughness: 0.95, sheen: 1, sheenRoughness: 0.85, specularIntensity: 0.08, clearcoat: 0, clearcoatRoughness: 0 },
  // 涂层尼龙：底层哑光，表面一层涂层的亮光，鼓包顶上有高光
  down: { roughness: 0.55, sheen: 0, sheenRoughness: 0, specularIntensity: 0.5, clearcoat: 0.55, clearcoatRoughness: 0.32 },
  pleated: { roughness: 0.8, sheen: 0.4, sheenRoughness: 0.6, specularIntensity: 0.2, clearcoat: 0, clearcoatRoughness: 0 },
  // 垂坠的薄料：有一层柔和的光
  skirt: { roughness: 0.6, sheen: 0.5, sheenRoughness: 0.4, specularIntensity: 0.35, clearcoat: 0, clearcoatRoughness: 0 },
  trousers: { roughness: 0.82, sheen: 0.5, sheenRoughness: 0.6, specularIntensity: 0.18, clearcoat: 0, clearcoatRoughness: 0 },
};

/** 皮带的质感：皮革与牛角扣，上过蜡，有一层柔和的光 */
export const BELT_FINISH: FabricFinish = { roughness: 0.5, sheen: 0, sheenRoughness: 0, specularIntensity: 0.5, clearcoat: 0.3, clearcoatRoughness: 0.4 };

/** 衬衫的纽扣数，按领口到下摆排序。 */
export const SHIRT_BUTTONS = 7;
/** 衬衫的版型：标准之外，修身与宽松只改衣身、袖窿、袖子的尺寸，其余裁剪相同 */
export const SHIRT_FITS = ['slim', 'regular', 'loose'] as const;
export type ShirtFit = (typeof SHIRT_FITS)[number];

type Tops = Record<'coat' | 'down', TopSpec> & { shirt: Record<ShirtFit, TopSpec> };

// 下口收量和纵向余量共同决定垂臂时的堆褶。宽松版袖窿更低，袖下缝相应缩短。
const sleeveEase = {
  slim: { slack: 0.01, cuffEase: 0.04 },
  regular: { slack: 0.028, cuffEase: 0.065 },
  loose: { slack: 0.025, cuffEase: 0.068 },
} satisfies Record<ShirtFit, Pick<SleeveSpec, 'slack' | 'cuffEase'>>;

// 同一人台共用肩斜和前袖窿挖深。不同版型的肩宽和腋下高度由 armhole 控制。
const maleShoulder = { slope: 0.34, scoop: 0.018 };
const femaleShoulder = { slope: 0.45, scoop: 0.027 };

// 衬衫：合身，下摆不塞进裤子
const maleSleeve: SleeveSpec = { bicep: 0.066, end: 0.04, reach: { arm: 2, beyond: 0.01 }, band: 0.06, ...sleeveEase.regular, cap: null };
const femaleSleeve: SleeveSpec = { ...maleSleeve, bicep: 0.058, end: 0.035, band: 0.055 };
const maleShirt: TopSpec = {
  figure: 'male',
  half: 'upper',
  ease: 0.016,
  drape: { top: [0.196, 0.136], hem: [0.2, 0.138] },
  block: { front: 0.265, back: 0.275, hem: 0.277, suppression: 0.005, dart: 0, ...maleShoulder },
  belt: null,
  hem: 0.78,
  hemRise: 0.07,
  armhole: { depth: 1.27, shoulder: 0.215, width: 0.07 },
  shoulder: 0.0,
  yoke: 1.39,
  closing: { style: 'placket', width: 0.034 },
  topstitch: true,
  sleeve: maleSleeve,
  collar: { neckline: 63, stand: 0.032, fall: { width: 0.05, point: 0.032 } },
  buttons: SHIRT_BUTTONS,
  cell: 0.016,
  fabric: FABRICS.shirt,
  quilting: null,
};
// 大衣：巴尔玛肯大衣（翻领、单排扣），宽松，长过臀部
const coatSleeve: SleeveSpec = { bicep: 0.082, end: 0.055, reach: { arm: 2, beyond: 0.025 }, band: 0, cuffEase: 0, slack: 0.02, cap: 0.04 };
const maleCoat: TopSpec = {
  figure: 'male',
  half: 'upper',
  ease: 0.03,
  drape: { top: [0.205, 0.15], hem: [0.235, 0.16] },
  spread: { chest: 0.06, hem: 0.005 },
  belt: { height: 1.07, girth: 0.82, width: 0.042, loops: COAT_LOOPS },
  hem: 0.66,
  hemRise: 0,
  armhole: { depth: 1.24, shoulder: 0.23, width: 0.08 },
  shoulder: -0.025,
  yoke: null,
  closing: { style: 'lap', width: 0.07 },
  topstitch: false,
  sleeve: coatSleeve,
  collar: { neckline: 61, stand: 0.03, fall: { width: 0.062, point: 0.035 } },
  buttons: 5,
  cell: 0.018,
  fabric: FABRICS.coat,
  quilting: null,
};
// 羽绒服：一格格充绒的绗缝，蓬松，下摆到胯；褶子被绗线分成一段段的鼓包
const downSleeve: SleeveSpec = { bicep: 0.098, end: 0.048, reach: { arm: 2, beyond: 0 }, band: 0, cuffEase: 0, slack: 0.02, cap: 0.03 };
const maleDown: TopSpec = {
  figure: 'male',
  half: 'upper',
  ease: 0.042,
  drape: { top: [0.215, 0.16], hem: [0.21, 0.155] },
  spread: { chest: 0, hem: 0 },
  belt: null,
  hem: 0.84,
  hemRise: 0,
  armhole: { depth: 1.23, shoulder: 0.235, width: 0.085 },
  shoulder: -0.012,
  yoke: 1.4,
  // 拉链门襟（挡风片）
  closing: { style: 'zip', width: 0.05 },
  topstitch: true,
  sleeve: downSleeve,
  // 立领：充了绒的高领座，不翻下来
  collar: { neckline: 63, stand: 0.04, fall: null },
  buttons: 0,
  cell: 0.018,
  fabric: FABRICS.down,
  quilting: { spacing: 0.1, puff: 0.014 },
};

// 女装：同样的款式，肩窄、袖子更细，胸线以下顺着腰臀垂落
const femaleShirt: TopSpec = {
  ...maleShirt,
  block: { front: 0.229, back: 0.225, hem: 0.247, suppression: 0.006, dart: 0.04, ...femaleShoulder },
  figure: 'female',
  ease: 0.014,
  drape: { top: [0.177, 0.103], hem: [0.179, 0.112] },
  hem: 0.873,
  hemRise: 0.046,
  armhole: { depth: 1.282, shoulder: 0.188, width: 0.06 },
  sleeve: femaleSleeve,
  collar: { neckline: 63, stand: 0.028, fall: { width: 0.046, point: 0.028 } },
};

const WARDROBES: Record<UpperFigure, Tops> = {
  male: {
    shirt: {
      // 修身：衣身贴近胸、腰，袖窿小而高，袖子细
      slim: {
        ...maleShirt,
        block: { front: 0.251, back: 0.26, hem: 0.261, suppression: 0.012, dart: 0, ...maleShoulder },
        ease: 0.01,
        drape: { top: [0.18, 0.125], hem: [0.18, 0.125] },
        armhole: { depth: 1.28, shoulder: 0.207, width: 0.065 },
        sleeve: { ...maleSleeve, bicep: 0.058, end: 0.037, ...sleeveEase.slim },
      },
      regular: maleShirt,
      // 宽松：落肩，袖窿低而深，衣身与袖子都有富余的布
      loose: {
        ...maleShirt,
        ease: 0.024,
        block: { front: 0.294, back: 0.30, hem: 0.31, suppression: 0, dart: 0, ...maleShoulder },
        // 放量主要留在肩宽、胸宽和下摆，避免胸前多出来的进深堆在门襟一侧。
        drape: { top: [0.225, 0.145], hem: [0.232, 0.165] },
        armhole: { depth: 1.24, shoulder: 0.232, width: 0.08 },
        sleeve: { ...maleSleeve, bicep: 0.08, end: 0.045, ...sleeveEase.loose },
      },
    },
    coat: maleCoat,
    down: maleDown,
  },
  female: {
    shirt: {
      slim: {
        ...femaleShirt,
        block: { front: 0.226, back: 0.213, hem: 0.244, suppression: 0.014, dart: 0.14, ...femaleShoulder },
        hem: 0.88,
        ease: 0.009,
        drape: { top: [0.158, 0.096], hem: [0.171, 0.108] },
        armhole: { depth: 1.29, shoulder: 0.182, width: 0.056 },
        sleeve: { ...femaleSleeve, bicep: 0.052, end: 0.035, ...sleeveEase.slim },
      },
      regular: femaleShirt,
      loose: {
        ...femaleShirt,
        block: { front: 0.248, back: 0.251, hem: 0.265, suppression: 0, dart: 0.06, ...femaleShoulder },
        hem: 0.865,
        ease: 0.022,
        drape: { top: [0.188, 0.106], hem: [0.19, 0.12] },
        armhole: { depth: 1.25, shoulder: 0.208, width: 0.072 },
        sleeve: { ...femaleSleeve, bicep: 0.072, end: 0.04, ...sleeveEase.loose },
      },
    },
    coat: {
      ...maleCoat,
      figure: 'female',
      ease: 0.028,
      drape: { top: [0.185, 0.14], hem: [0.24, 0.165] },
      spread: { chest: 0.045, hem: 0.01 },
      belt: { height: 1.09, girth: 0.67, width: 0.038, loops: COAT_LOOPS },
      armhole: { depth: 1.25, shoulder: 0.202, width: 0.07 },
      sleeve: { ...coatSleeve, bicep: 0.072, end: 0.05 },
      collar: { neckline: 61, stand: 0.028, fall: { width: 0.058, point: 0.032 } },
    },
    down: {
      ...maleDown,
      figure: 'female',
      ease: 0.04,
      drape: { top: [0.185, 0.145], hem: [0.212, 0.15] },
      armhole: { depth: 1.24, shoulder: 0.208, width: 0.075 },
      sleeve: { ...downSleeve, bicep: 0.087, end: 0.044 },
    },
  },
};

// 下装：腰头扣在腰上，其余从胯上垂下来
const waist: WaistSpec = { top: 1.06, width: 0.034, ease: 0.002 };
const RIGHT_ANGLE = Math.PI / 2;

const pleated: PleatedSpec = {
  half: 'lower',
  style: 'pleated',
  waist,
  length: 0.46,
  pleats: 20,
  pitch: 0.105,
  yoke: { depth: 0.16, flare: 0.44 },
  flare: 0.2,
  crease: 1.7 * RIGHT_ANGLE,
  cell: 0.0155,
  fabric: FABRICS.pleated,
  quilting: null,
};
const skirt: FlaredSpec = {
  half: 'lower',
  style: 'flared',
  waist,
  length: 0.86,
  sweep: 2.4 * RIGHT_ANGLE,
  cell: 0.021,
  fabric: FABRICS.skirt,
  quilting: null,
};
const trousers: TrousersSpec = {
  half: 'lower',
  style: 'trousers',
  waist,
  belt: { width: 0.026, loops: TROUSER_LOOPS },
  fly: -1,
  // 屈髋时臀围松量、放出的裆深和大腿根余量会一起挤到前腰，三者按同一人台配合。
  ease: 0.005,
  rise: 0.006,
  // 参考 MakeHuman Suits 01 双排扣正装的裤片截面，围度按人台和屈膝余量调整。
  leg: { thigh: [0.089, 0.1], knee: [0.081, 0.09], hem: [0.067, 0.079] },
  hem: -0.055,
  crease: 0.8 * RIGHT_ANGLE,
  cell: 0.012,
  fabric: FABRICS.trousers,
  quilting: null,
};

const BOTTOMS = { pleated, skirt, trousers };

/** 上装按人台选纸样，下装只有一套。相同选择返回同一对象，用作模拟缓存的键。 */
export function garmentSpec(kind: TopKind, fit: ShirtFit, upperFigure: UpperFigure): TopSpec;
export function garmentSpec(kind: GarmentKind, fit: ShirtFit, upperFigure: UpperFigure): GarmentSpec;
export function garmentSpec(kind: GarmentKind, fit: ShirtFit, upperFigure: UpperFigure): GarmentSpec {
  const tops = WARDROBES[upperFigure];
  if (kind === 'shirt') return tops.shirt[fit];
  if (kind === 'coat' || kind === 'down') return tops[kind];
  return BOTTOMS[kind];
}

export const DEFAULT_PLEATED_LENGTH = Math.round(pleated.length * 100);

/** 衬衫袖长的调节范围：袖口到手臂的哪里（1 为手肘，2 为手腕），最短一档没有袖子。再往上，宽松版的袖口会高过袖窿底 */
export const SLEEVE_LENGTH = { min: 0.5, max: 2, step: 0.05 };
/** 袖口在小臂中段以上时去掉袖头：袖头按手腕收紧，再往上扣不住 */
const CUFF_FROM = 1.5;
/** 到上臂的这个位置为止是直筒的短袖，再长才向手腕收细 */
const STRAIGHT_TO = 0.75;

/** 袖口离开手腕到这里，屈肘余量减到 0：袖头扣在小臂上不会下滑，余量不减就全堆在它上方；屈肘时短袖口往上滑一点即可，不必够到手腕 */
const SLACK_FROM = 1.9;

/** 裁短衬衫的袖子。袖山、袖肥不变，不收进袖头的袖口没有收量 */
function resizeSleeve(base: TopSpec, arm: number): TopSpec {
  const full = base.sleeve;
  if (!full || arm >= SLEEVE_LENGTH.max) return base;
  if (arm <= SLEEVE_LENGTH.min) return { ...base, sleeve: null };
  /** 从 from 的 0 到最长的 1 */
  const towardFull = (from: number) => Math.max(0, (arm - from) / (SLEEVE_LENGTH.max - from));
  return {
    ...base,
    sleeve: {
      ...full,
      end: full.bicep + (full.end - full.bicep) * towardFull(STRAIGHT_TO),
      reach: { arm, beyond: 0 },
      slack: full.slack * towardFull(SLACK_FROM),
      ...(arm < CUFF_FROM && { band: 0, cuffEase: 0 }),
    },
  };
}

/** 裁片生成与镜头取景使用相同的成衣尺寸。 */
export function sizedGarment(spec: GarmentSpec, pleatedLength: number | null, sleeve = SLEEVE_LENGTH.max): GarmentSpec {
  if (spec.half === 'upper') return resizeSleeve(spec, sleeve);
  return spec.style === 'pleated' && pleatedLength !== null ? resizePleats(spec, pleatedLength) : spec;
}

/** 改长时保留原版的裙摆围度。布幅和褶数固定，按原角度一直外扩会把折回去的褶底耗尽。 */
export function resizePleats(base: PleatedSpec, cm: number): PleatedSpec {
  const length = cm / 100;
  const { depth } = base.yoke;
  const flare = length <= base.length ? base.flare : Math.asin(Math.sin(base.flare) * (base.length - depth) / (length - depth));
  return { ...base, length, flare };
}

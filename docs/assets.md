# Models, datasets, and acknowledgments

[HandRef](../README.md) includes the assets needed to run the app. Training coordinates, held-out poses, manual labels, camera recordings, raw photographs, original body meshes, and motion capture files are local inputs for specific offline tasks. Review the terms of each dataset before using or redistributing its derivatives.

## Hand models and tracking

| Asset | Origin and use |
| --- | --- |
| [hand-right.glb](../public/models/hand-right.glb) | A 25-joint generic hand from [WebXR Input Profiles](https://github.com/immersive-web/webxr-input-profiles). HandRef mirrors it for the left hand. [MIT notice](../scripts/licenses/webxr-assets.md) |
| [selftest-hand.jpg](../public/models/selftest-hand.jpg) | A render of the HandRef model used to check camera detection at startup. Regenerate it when the hand appearance changes. |
| [hand_landmarker.task.gzip](../src/tracking/hand_landmarker.task.gzip) | MediaPipe Hand Landmarker float16 model from a [pinned asset revision](https://github.com/moayuisuda/handref-assets/blob/c687ea1e3337c6c40a35c1f19c55d74e703fa958/models/hand_landmarker.task.gzip). |
| [posePrior.json](../src/tracking/posePrior.json) | Pose distributions learned from InterHand2.6M and, for the thumb, FreiHAND. [Training procedure](../bench/README.md#pose-prior) |
| [orderModel.json](../src/tracking/occlusion/orderModel.json) | Finger depth ordering learned from detections and depth annotations in the FreiHAND training split. [Evaluation and training](../bench/occlusion/README.md) |

The [asset plugin](../scripts/trackingAssets.ts) packages the camera model with the JavaScript loader and WebAssembly binary from the installed MediaPipe package. It writes the HandRef license and notices for MediaPipe, Three.js, Geist, Geist Mono, the WebXR hand model, and tinyNeDO to `dist/licenses/`.

### InterHand2.6M

The [InterHand2.6M](https://mks0601.github.io/InterHand2.6M/) training annotations supply the joint positions in `bench/data/interhand-poses.json` and the held-out poses in `bench/data/heldout-poses.json`. The [project license](https://github.com/facebookresearch/InterHand2.6M/blob/main/LICENSE) is [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). When sharing covered material, give credit, link to the license, and indicate changes. Commercial use requires separate permission.

Gyeongsik Moon, Shoou-I Yu, He Wen, Takaaki Shiratori, and Kyoung Mu Lee. *InterHand2.6M: A Dataset and Baseline for 3D Interacting Hand Pose Estimation from a Single RGB Image.* ECCV 2020.

### FreiHAND

The [FreiHAND](https://lmb.informatik.uni-freiburg.de/projects/freihand/) training annotations supply `bench/data/freihand-poses.json`. The evaluation photos and annotations are obtained separately. The [dataset terms](https://lmb.informatik.uni-freiburg.de/resources/datasets/FreihandDataset.en.html) limit use to research, prohibit commercial use, and require citation. They do not explicitly address redistribution of extracted coordinates or deployment of trained models. Confirm permission for those uses with the rights holders.

Christian Zimmermann, Duygu Ceylan, Jimei Yang, Bryan Russell, Max Argus, and Thomas Brox. *FreiHAND: A Dataset for Markerless Capture of Hand Pose and Shape from Single RGB Images.* ICCV 2019.

### HaGRIDv2

The [occlusion experiments](../bench/occlusion/README.md) use HaGRIDv2 images for independent evaluation. The images are obtained separately. The [HaGRID license](https://github.com/hukenovs/hagrid/blob/master/license/en_us.pdf) sets attribution and share-alike conditions.

## Body geometry and motion

The lower-body mesh comes from [MakeHuman](https://github.com/makehumancommunity/makehuman) CC0 assets. The young adult female mesh uses the slim target at 68% with average muscle mass. [legMesh.ts](../bench/legMesh.ts) prepares the mesh and rig. [legFit.ts](../bench/legFit.ts) fits the collision geometry.

To regenerate the mannequins after changing a preset, copy these files from MakeHuman into `bench/data/makehuman/` in a single flat directory.

| MakeHuman directory | Files |
| --- | --- |
| `data/3dobjs/` | `base.obj` |
| `data/rigs/` | `default.mhskel`, `default_weights.mhw` |
| `data/targets/macrodetails/` | `caucasian-female-young.target`, `asian-female-young.target`, `african-female-young.target`, `universal-female-young-averagemuscle-minweight.target` |

The full-body mannequin worn by the daxiushan uses the same mesh and rig, cut at the neck. Its hands are generalized like the feet: [mitten.ts](../bench/mitten.ts) cuts the mesh at the wrist and lofts the palm and four closed fingers as one block with a separate thumb, slightly smaller than the mesh's own hand. The hand moves as one piece at the wrist. [bodyMesh.ts](../bench/bodyMesh.ts) lowers the arms, smooths the torso and bust into a dress form, and tapers the gap between the thighs. [body.ts](../bench/body.ts) fits the torso, arms and hands; the legs reuse the lower-body collision geometry.

Run `npm run fit-forms` at the repository root. It overwrites [legs.glb](../public/models/legs.glb), [legs.json](../src/torso/legs.json), [body.glb](../public/models/body.glb), and [body.json](../src/torso/body.json). Review the outputs together and run `npm run test:cloth`.

The [precomputed shapes](../src/garment/baked/) come from the app's own simulation: each garment standing, in its default pose, and in the kneeling poses (`bakedPoses` in [poses.ts](../src/garment/poses.ts)), at both detail settings, so showing them does not repeat the work. After changing patterns, fabrics, poses, mannequins, or the cloth solver, run `npm run bake-garments` on a WebGPU machine. Add a name such as `-- yukata` to redo only that garment. `npm run test:cloth` fails when the files are out of date.

The male and female upper bodies in [figures.ts](../src/torso/figures.ts) remain hand-written ellipsoids and cones. Their sizes and positions were fitted to MakeHuman's young adult meshes. The female uses the same mix as the lower body, scaled to the same hip height. The male averages the three `*-male-young.target` files at 1.75 m.

Lower-body poses draw on the [CMU Motion Capture Database](https://mocap.cs.cmu.edu/). CMU permits inclusion in commercial products and prohibits selling the motion data itself, even after format conversion. [presets.ts](../src/torso/presets.ts) records clip and frame references and adjustments for the seated and kneeling poses.

The data used in this project was obtained from mocap.cs.cmu.edu. The database was created with funding from NSF EIA-0196217.

The zuoyi bow follows written descriptions of the gesture: [The Paper](https://www.thepaper.cn/newsDetail_forward_26735360) for closed fingers, palms turned inward, rounded arms, and a slight forward lean, and [NTDTV](https://www.ntdtv.com/gb/2019/01/19/a102492659.html) for the right hand on the outside for women. Sources disagree on which hand goes outside; the mannequin follows the women's form.

## Cloth solver network

[tinynedo-v3-w32.f16.bin](../src/garment/nedo/tinynedo-v3-w32.f16.bin) holds the pretrained half-precision weights of Tiny-NeDO v3 from [tinyNeDO](https://github.com/wrong-nebula/tinyNeDO) (Apache-2.0), a compact version of [NeDO](https://zhoujingyu.com/nedo/). The file is unmodified. [network.wgsl](../src/garment/nedo/network.wgsl) evaluates it and [NeuralOptimizer.ts](../src/garment/nedo/NeuralOptimizer.ts) builds its vertex clusters. [License](../scripts/licenses/tinynedo.txt) · [Notice](../scripts/licenses/tinynedo-notice.txt)

## Trouser patterns

The [trouser draft](../src/garment/draftTrousers.ts) uses waist, hip, crotch, knee, and hem construction lines from [Wuyi University’s womenswear pattern design material](https://www.wyu.edu.cn/__local/8/FF/74/C701B2F537C2470ABF93ED9154E_BCE00015_49D3E1.pdf#page=20). [FreeSewing Titan 4.10.2](https://www.npmjs.com/package/@freesewing/titan/v/4.10.2) and [Charlie](https://freesewing.eu/docs/designs/charlie/options/) informed the front and back crotch measurements and panel widths around the crease.

Cross-sections of Margaret Toigo’s [MakeHuman Suits 01](https://static.makehumancommunity.org/assets/assetpacks/suits01.html) double-breasted suits (CC0) informed leg proportions near 1%, 40%, and 70% of the trouser height above the hem. HandRef constructs the panels, seams, and creases on its own body geometry. The original OBJ files and textures are excluded.

## Yukata patterns

HandRef draws two yukata. The [full-length women’s yukata](../src/garment/robe.ts) is cut in one length from shoulder to hem, slightly longer than the mannequin is tall, and the extra length is [folded over at the waist](../src/garment/kitsuke.ts) as an ohashori under the obi. The separate [wrapped skirt](../src/garment/wrapSkirt.ts) is the lower half of a two-piece (二部式) set, for the seated and kneeling poses of the lower-body mannequin. Published measurements are converted to the mannequins’ own hip, sleeve, and torso lengths. No pattern diagram is reproduced.

- [Wayo Women’s University](https://wayo.repo.nii.ac.jp/records/852) supplied the proportional formulas for panel widths, sleeve length, armhole, underarm opening, neckline, overlap, and collar width. [Aichi University of Education](https://aue.repo.nii.ac.jp/record/3357/files/kenkyukasei39114.pdf) and [Yokohama National University](https://kimono-bunka.ynu.ac.jp/nuikata_en/01/07.html) were used to check the construction.
- [Mizuno Senkojo](https://hanten.jp/home/goods/nibushikikimono/size/), [KeiMade](https://keimade.com/two-piece-kimono-jp/), and [JP3213789U](https://patents.google.com/patent/JP3213789U/en) informed the wrapped skirt’s length, raised front waist, and shorter under layer.
- [Kitsuke School](https://kitsuke-school.jp/basic/1547) and [Kitsuke Tokyo](https://kitsuke-tokyo.info/column/half-width-obi) informed the half-width obi and the pleats of the bow.
- Fabric weight comes from a [535–550 g cotton bolt](https://nuitori.com/koubai-4296). Bending stiffness falls within the [KES measurements for plain-weave cotton](https://core.ac.uk/download/pdf/229215627.pdf).
- Shear stiffness is the mean of the used cotton bedsheets in a [Sugiyama Jogakuen KES study](https://sugiyama-sotsuten.com/wp/wp-content/uploads/2022/02/56ba9945bd8a8fda00be874f833ec01e.pdf), read from its chart. Friction follows the [Aichi Center for Industry and Science Technology](https://www.aichi-inst.jp/other/up_docs/no260_04.pdf) KES value for standard cotton cloth, 0.159.

The size of the pre-tied bow, the depth of the ohashori, the lift of the front hem corners, the side seam curve of the skirt, and the depth of the side tucks have no published source. They are fitted to the mannequins.

## Daxiushan pattern

The [daxiushan draft](../src/garment/openRobe.ts) is proportioned from a flat-lay photograph of a Song dynasty wide-sleeved robe with a short front and a long back. The project owner supplied the photograph; it carries Weibo and Zhihu watermarks, and the artifact and its published dimensions have not been identified. Lengths were read from the image and scaled by assuming a 115 cm front, which gives a 157 cm back, 202 cm across both sleeves, 72 cm deep sleeves, and a 9 cm collar band. The side slits are only partly visible, so their height is an estimate. A flat-lay photograph of a round-collared dragon robe from the same source was used to check the rounded corner under the sleeve, and two photographs of modern robes being worn were used to check the collar, train, and sleeve folds. None of these photographs is included in the repository.

No published fabric measurements were found for this garment. The cloth is a heavy silk of about 120 g/m², with its bending stiffness chosen so that the sleeves hang in broad folds as in the worn photographs. Its other parameters are shared with the yukata cotton, as described in [garments.ts](../src/garment/garments.ts).

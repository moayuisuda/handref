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

The [asset plugin](../scripts/trackingAssets.ts) packages the camera model with the JavaScript loader and WebAssembly binary from the installed MediaPipe package. It writes the HandRef license and notices for MediaPipe, Three.js, Geist, Geist Mono, and the WebXR hand model to `dist/licenses/`.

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

To regenerate the lower body after changing a preset, copy these files from MakeHuman into `bench/data/makehuman/` in a single flat directory.

| MakeHuman directory | Files |
| --- | --- |
| `data/3dobjs/` | `base.obj` |
| `data/rigs/` | `default.mhskel`, `default_weights.mhw` |
| `data/targets/macrodetails/` | `caucasian-female-young.target`, `asian-female-young.target`, `african-female-young.target`, `universal-female-young-averagemuscle-minweight.target` |

Run `npm run fit-legs` at the repository root. It overwrites [legs.glb](../public/models/legs.glb) and [legs.json](../src/torso/legs.json). Review both outputs together and run `npm run test:cloth`.

Lower-body poses draw on the [CMU Motion Capture Database](https://mocap.cs.cmu.edu/). CMU permits inclusion in commercial products and prohibits selling the motion data itself, even after format conversion. [presets.ts](../src/torso/presets.ts) records clip and frame references and adjustments for the seated and kneeling poses.

The data used in this project was obtained from mocap.cs.cmu.edu. The database was created with funding from NSF EIA-0196217.

## Trouser patterns

The [trouser draft](../src/garment/draftTrousers.ts) uses waist, hip, crotch, knee, and hem construction lines from [Wuyi University’s womenswear pattern design material](https://www.wyu.edu.cn/__local/8/FF/74/C701B2F537C2470ABF93ED9154E_BCE00015_49D3E1.pdf#page=20). [FreeSewing Titan 4.10.2](https://www.npmjs.com/package/@freesewing/titan/v/4.10.2) and [Charlie](https://freesewing.eu/docs/designs/charlie/options/) informed the front and back crotch measurements and panel widths around the crease.

Cross-sections of Margaret Toigo’s [MakeHuman Suits 01](https://static.makehumancommunity.org/assets/assetpacks/suits01.html) double-breasted suits (CC0) informed leg proportions near 1%, 40%, and 70% of the trouser height above the hem. HandRef constructs the panels, seams, and creases on its own body geometry. The original OBJ files and textures are excluded.

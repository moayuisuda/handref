# HandRef 发布

- 发布前先取得用户明确同意，预览许可不含正式部署。不要发布实验、调参和中间版本。一次发布包含本次确认的所有产品改动，完成测试和基准检查后再发布。
- 公开仓库 moayuisuda/handref 的 GitHub Pages 从 main 根目录自动发布。moayuisuda/handref-app 推送 main 只运行 CI，推送其他分支会自动生成 Cloudflare Pages 预览。
- 将本次代码、配置、模型和新增文件提交到 Git。正式发布前先合并到 main。核对分支、HEAD、git status --porcelain 和 origin/main，确保工作区干净且本地与远端提交一致。状态变化必须停止并查明原因。
- 测试和基准只在本地执行。正式发布前在具备 WebGPU 的本机运行 npm test，包含多帧布料回归。GitHub Actions 负责类型检查、构建、部署和线上文件校验。通过本地回归后按 CLAUDE.md 手动指定已确认的 main 提交发布。
- 发布目标为 Cloudflare Pages 的独立项目 handref，生产分支 main。只上传 npm run build 生成的 dist/。不用 Pages Functions。预览使用独立分支名。
- 发布后将线上所有静态文件与本次构建按 SHA-256 比对，检查首页、中英文关于页、手部和服装。更改资源加载方式时，须经许可在现有浏览器实测摄像头，切换域名后在 https://handref.top 再验。报告 main 提交号、部署 ID 和核验结果，保留回退路径。
- 不自动切换 DNS、删除原站、充值或启用付费服务。操作范围以本次用户授权为准。

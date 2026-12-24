# HandRef

遵守 [AGENTS.md](AGENTS.md) 的发布要求。站点为 https://handref.top ，www 跳转至根域名。Cloudflare Pages 项目为 handref，默认地址为 https://handref.pages.dev 。

根域和 www 均绑定到该 Pages 项目并开启 Cloudflare 代理。www 的 301 跳转由 handref.top 下的 Single Redirects 规则 `HandRef www to apex` 管理，保留路径和查询参数。Pages 的 `_redirects` 不支持按来源域名匹配。切换域名后检查 `https://www.handref.top/about/?ref=verify` 是否跳到 `https://handref.top/about/?ref=verify`。

临时访问限制启用时，由 handref.top 的 Single Redirects 规则 `HandRef regional notice` 管理。中国大陆、香港、澳门、台湾、越南、日本、韩国、新加坡及俄罗斯正常访问，其余地区仅放行公告、中英日关于页（包括无尾斜杠入口）及所需的图标、样式和字体。用 `node scripts/verify-pages.mjs --print-redirect` 生成匹配条件，匹配到的请求 302 跳转到 `https://handref.top/notice/`，不保留查询参数。受限地区的构建机在独立部署地址校验全部文件，在正式域名校验公开页面、资源和跳转。恢复开放或回退到没有公告页的旧版本前，先停用该规则。

通过 [GitHub Actions](https://github.com/moayuisuda/handref-app/actions/workflows/handref.yml) 发布。选择 Run workflow，留空 production_sha 生成预览。正式发布须选择 main 并填写已确认的完整提交 SHA。命令行等价操作如下，按授权二选一。

```bash
# 预览 main
gh workflow run handref.yml --ref main -f production_sha=
# 正式发布当前已确认的 main
gh workflow run handref.yml --ref main -f production_sha="$(git rev-parse HEAD)"
```

Actions 使用仓库变量 CLOUDFLARE_ACCOUNT_ID 和密钥 CLOUDFLARE_API_TOKEN（指定账号的 Pages 编辑权限）。只在部署步骤使用令牌。检查工作流摘要里的部署 ID、URL、提交号及文件校验结果。需要回退时，获准后在 Cloudflare Pages 项目中选择上一条已核验的生产部署。

迁移前的 Netlify 站点 handref-183（团队 moayuisuda-mtikkd8）和 Xget 保留用于回退。原版提交 28dc3fc。未经明确授权不得重新部署 Netlify、改动 Xget 或其他项目。

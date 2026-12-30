import {build} from 'esbuild';
import {mkdir, copyFile, rm} from 'node:fs/promises';
import {fileURLToPath} from 'node:url';
import {join} from 'node:path';
const here = fileURLToPath(new URL('.', import.meta.url));
const out = join(here, '../motionsense/static');
await rm(out,{recursive:true,force:true});
await mkdir(out,{recursive:true});
await build({entryPoints:[join(here,'src/app.js')], bundle:true, format:'esm', minify:true, target:'es2022', outfile:join(out,'app.js'), legalComments:'eof'});
for (const f of ['index.html','style.css']) await copyFile(join(here,'src',f),join(out,f));
await copyFile(join(here,'node_modules/three/LICENSE'),join(out,'THREE-LICENSE.txt'));

for (const f of ['swagger-ui-bundle.js','swagger-ui.css','favicon-32x32.png','swagger-ui-bundle.js.LICENSE.txt','LICENSE','NOTICE']) {
  await copyFile(join(here,'node_modules/swagger-ui-dist',f),join(out,f==='LICENSE'||f==='NOTICE'?'SWAGGER-'+f:f));
}

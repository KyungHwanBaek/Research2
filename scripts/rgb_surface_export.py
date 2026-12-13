"""Standard binary glTF export and independent buffer/readback checks."""
import argparse,json,struct,numpy as np,trimesh
from rgb_surface_common import OUT,ROOT,save,sha
def run(validate_only=False):
 record=json.loads((OUT/'research_record.json').read_text());source=ROOT.__class__(record['selected_mesh']);folder=OUT/'deliverables';folder.mkdir(exist_ok=True);dest=folder/'RGB_reconstruction_balanced.glb';m=trimesh.load(str(source),force='mesh',process=False)
 def material_setup(tree):
  if not tree.get('materials'):tree['materials']=[{}]
  for mat in tree['materials']:
   mat['doubleSided']=True;pbr=mat.setdefault('pbrMetallicRoughness',{});pbr['metallicFactor']=0.;pbr['roughnessFactor']=1.
  for mesh in tree['meshes']:
   for prim in mesh['primitives']:prim.setdefault('material',0)
 if not validate_only:m.export(str(dest),file_type='glb',tree_postprocessor=material_setup)
 r=trimesh.load(str(dest),force='mesh',process=False);assert len(r.faces)==len(m.faces) and len(r.vertices)==len(m.vertices);position_error=float(np.abs(r.vertices-m.vertices).max());assert position_error<1e-4
 data=dest.read_bytes();magic,version,total=struct.unpack('<4sII',data[:12]);assert magic==b'glTF' and version==2 and total==len(data);length,kind=struct.unpack('<I4s',data[12:20]);assert kind==b'JSON';j=json.loads(data[20:20+length]);offset=20+length;binlen,bintype=struct.unpack('<I4s',data[offset:offset+8]);assert bintype==b'BIN\x00' and offset+8+binlen==len(data);assert not j['buffers'][0].get('uri')
 for view in j['bufferViews']:assert view.get('byteOffset',0)+view['byteLength']<=binlen
 # PBR materials cause some loaders to expose TextureVisuals even with
 # COLOR_0. Check the actual standard vertex-color buffer independently.
 attribute=j['meshes'][0]['primitives'][0]['attributes']['COLOR_0'];accessor=j['accessors'][attribute];view=j['bufferViews'][accessor['bufferView']];components={'VEC3':3,'VEC4':4}[accessor['type']];dtype={5121:np.dtype('uint8'),5126:np.dtype('<f4')}[accessor['componentType']];stride=view.get('byteStride',components*dtype.itemsize);start=offset+8+view.get('byteOffset',0)+accessor.get('byteOffset',0);color=np.ndarray((accessor['count'],components),dtype=dtype,buffer=data,offset=start,strides=(stride,dtype.itemsize));original=m.visual.vertex_colors[:,:components];assert accessor['count']==len(m.vertices)
 if dtype==np.dtype('uint8'):assert np.array_equal(color,original)
 else:assert np.allclose(color,original/255.,atol=1e-6)
 save(folder/'model_manifest.json',{'source':str(source),'source_sha256':sha(source),'glb':str(dest),'glb_sha256':sha(dest),'exporter':'trimesh '+trimesh.__version__,'readback_library':'trimesh','triangles':len(m.faces),'readback_triangles':len(r.faces),'readback_vertices':len(r.vertices),'max_coordinate_rounding_error_m':position_error,'geometry_transformed_or_simplified':False,'units':'meters in original RGB camera gauge','standard_GLB_BIN_chunk':True,'LiDAR_used':False});print('VERIFIED_GLB',len(m.faces),'triangles',round(len(data)/1048576,1),'MiB',flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--validate-only',action='store_true');run(p.parse_args().validate_only)

"""npu.py <original model dir> <speech.safetensors> <speech-npu.xml>: the speech model's encoder as an 8-bit OpenVINO network for exactly 20 seconds"""
import os,sys,tempfile,nncf,openvino as ov,torch
from transformers.models.cohere_asr_v2.modeling_cohere_asr_v2 import CohereAsrV2ForConditionalGeneration
base,weights,out=sys.argv[1:];FRAMES=2000
with tempfile.TemporaryDirectory() as d:
    os.symlink(os.path.abspath(base+"/config.json"),d+"/config.json");os.symlink(os.path.abspath(weights),d+"/model.safetensors")
    m=CohereAsrV2ForConditionalGeneration.from_pretrained(d,attn_implementation="eager",dtype=torch.float32).eval()
class Encoder(torch.nn.Module):
    def __init__(s): super().__init__();s.e=m.model.encoder;s.p=m.model.multi_modal_projector if not hasattr(m.model.decoder,"proj") else m.model.decoder.proj
    def forward(s,mel,m1,m2,m3):                          # mel [1,frames,128]; masks after each halving, 1 where there is sound
        x=mel.unsqueeze(1);masks=iter([m1,m2,m2,m3,m3])
        for l in s.e.subsampler.layers:
            x=l(x)
            if isinstance(l,torch.nn.Conv2d): x=x*next(masks)[:,None,:,None]
        x=x.transpose(1,2);x=s.e.subsampler.linear(x.reshape(1,x.shape[1],-1))
        pos=s.e.rotary_emb(x,torch.arange(x.shape[1])[None]);a=((1-m3)*-1e4)[:,None,None,:]
        for b in s.e.layers: x=b(x,attention_mask=a,conv_mask=m3[:,None,None,:]>.5,position_embeddings=pos)
        return s.p(s.e.out_norm(x))
half=lambda n:(n-1)//2+1
a=half(FRAMES);x=(torch.randn(1,FRAMES,128),torch.ones(1,a),torch.ones(1,half(a)),torch.ones(1,half(half(a))))
o=ov.convert_model(torch.export.export(Encoder().eval(),x));o.reshape({i:list(e.shape) for i,e in zip(o.inputs,x)})
with tempfile.TemporaryDirectory() as d:
    ov.save_model(o,d+"/half.xml");o=ov.Core().read_model(d+"/half.xml")     # in half precision first, as the released file was
    ov.save_model(nncf.compress_weights(o,mode=nncf.CompressWeightsMode.INT8_SYM),out)

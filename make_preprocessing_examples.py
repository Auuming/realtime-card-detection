"""Show three actual processing operations without changing the test inputs."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from vision import warp


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--labels',type=Path,default=Path('validation/demo_validation_labels.json'))
    p.add_argument('--videos-dir',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    args=p.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    m=json.loads(args.labels.read_text())
    label=next(f for f in m['frames'] if f['source']=='theme-later' and f['frame']==150)
    card=next(c for c in label['cards'] if c['card_id']==38517737)
    c=cv2.VideoCapture(str(args.videos_dir/m['sources'][label['source']]['file']));c.set(1,label['frame']);ok,image=c.read();c.release()
    if not ok:raise ValueError('Cannot decode preprocessing example')
    args.output_dir.mkdir(parents=True,exist_ok=True)
    poly=np.float32(card['polygon']);x1,y1=poly.min(0).astype(int)-12;x2,y2=poly.max(0).astype(int)+12
    x1,y1=max(0,x1),max(0,y1)
    raw=image[y1:y2,x1:x2].copy();outlined=raw.copy();cv2.polylines(outlined,[(poly-[x1,y1]).astype(int)],True,(0,190,0),2)
    corrected=warp(image,poly)
    fig,ax=plt.subplots(1,2,figsize=(7,4),layout='constrained')
    ax[0].imshow(cv2.cvtColor(outlined,cv2.COLOR_BGR2RGB));ax[0].set_title('Before: tilted card region')
    ax[1].imshow(cv2.cvtColor(corrected,cv2.COLOR_BGR2RGB));ax[1].set_title('M1: perspective warp 252 x 352')
    for a in ax:a.axis('off')
    fig.savefig(args.output_dir/'perspective.png',dpi=170);plt.close(fig)
    h,w=corrected.shape[:2];art=corrected[int(.16*h):int(.73*h),int(.09*w):int(.91*w)]
    gray=cv2.cvtColor(art,cv2.COLOR_BGR2GRAY)
    fig,ax=plt.subplots(1,2,figsize=(7,4),layout='constrained')
    ax[0].imshow(cv2.cvtColor(art,cv2.COLOR_BGR2RGB));ax[0].set_title('Before: artwork in color')
    ax[1].imshow(gray,cmap='gray',vmin=0,vmax=255);ax[1].set_title('M2: grayscale artwork')
    for a in ax:a.axis('off')
    fig.savefig(args.output_dir/'grayscale.png',dpi=170);plt.close(fig)
    small=cv2.resize(gray,(48,48),interpolation=cv2.INTER_AREA).astype(np.float32)
    blurred=cv2.GaussianBlur(small,(3,3),0)
    fig,ax=plt.subplots(1,3,figsize=(10,4),layout='constrained')
    for a,img,title in zip(ax,[small,blurred,np.minimum(np.abs(small-blurred)*8,255)],['Before: grayscale 48 x 48','M3: Gaussian blur 3 x 3','Absolute difference x8 (display only)']):
        a.imshow(img,cmap='gray',vmin=0,vmax=255,interpolation='nearest');a.set_title(title,fontsize=10);a.axis('off')
    fig.savefig(args.output_dir/'gaussian.png',dpi=170);plt.close(fig)
    gx=cv2.Sobel(blurred,cv2.CV_32F,1,0);gy=cv2.Sobel(blurred,cv2.CV_32F,0,1)
    fig,ax=plt.subplots(1,2,figsize=(7,4),layout='constrained')
    ax[0].imshow(blurred,cmap='gray');ax[0].set_title('Smoothed artwork')
    ax[1].imshow(cv2.magnitude(gx,gy),cmap='gray');ax[1].set_title('Sobel magnitude: extra feature view')
    for a in ax:a.axis('off')
    fig.savefig(args.output_dir/'sobel.png',dpi=170);plt.close(fig)
    (args.output_dir/'provenance.json').write_text(json.dumps({'source':m['sources'][label['source']], 'frame':150,'card_id':38517737,
        'polygon':card['polygon'],'warp_dimensions':[252,352],'artwork_region':[.16,.73,.09,.91], 'gradient_input_size':[48,48],
        'gaussian_kernel':[3,3],'gaussian_sigma':0,'noise_added':False,'difference_gain_display_only':8,
        'note':'Illustration only. No augmented/noisy cases added to comparison. Grayscale/blur are on the classical artwork branch; classifier uses RGB.'},indent=2))

if __name__=='__main__':main()

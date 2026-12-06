"""Export measured comparison tables, figures and a Thai interpretation."""
import argparse
import csv
import json
from pathlib import Path


def export(report, labels, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    def save_figure(figure, path):
        figure.savefig(path, dpi=180)
        if path.suffix == '.svg':
            path.write_text('\n'.join(line.rstrip() for line in path.read_text().splitlines()) + '\n')
    output.mkdir(parents=True, exist_ok=True)
    variants=report['variants']; names=list(report['protocol']['variants'])
    columns=['variant','known_targets','correct','wrong','unknown_or_missed','correct_rate','accepted_known_precision',
             'identity_macro_recall','oracle_correct','background_false_accepts','background_crops','median_ms_per_detected_crop','p95_ms_per_detected_crop',
             'common_support_correct','common_support_total']
    rows=[]
    for name in names:
        r=variants[name];m=r['overall'];t=r['latency']['detected'];common=r['shared_classifier_support']['overall']
        rows.append(dict(zip(columns,[name,m['known_targets'],m['end_to_end_correct_id'],m['end_to_end_wrong_accepted_id'],m['known_unknown_or_missed'],
             m['end_to_end_id_rate'],m['known_identity_precision'],m['identity_macro_recall'],m['oracle_correct_id'],m['negative_false_accepts'],m['negative_crops'],
             t['median_ms'],t['p95_ms'],common['end_to_end_correct_id'],common['known_targets']])))
    with (output/'summary.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=columns,lineterminator="\n");writer.writeheader();writer.writerows(rows)
    case_meta={c['id']:c for c in report['cases']}
    with (output/'case_predictions.csv').open('w',newline='') as stream:
        fields=['variant','case','kind','source','frame','split','expected_card_id','predicted_card_id','accepted_method','score','pixel_sha256','median_ms']
        writer=csv.DictWriter(stream,fieldnames=fields,lineterminator="\n");writer.writeheader()
        for name in names:
            r=variants[name]
            for uid,pred in r['case_predictions'].items():
                c=case_meta[uid]
                writer.writerow(dict(zip(fields,[name,uid,c['kind'],c['source'],c['frame'],c['split'],c['expected_card_id'],pred['card_id'],pred['method'],
                    pred['candidates'][0]['score'] if pred['candidates'] else None,c['pixel_sha256'],float(np.median(r['case_latency_ms'][uid]))])))
    # Case-paired outcomes, retaining rejections as a separate outcome.
    outcomes={}
    for name in names:
        outcomes[name]={}
        for frame,label in zip(variants[name]['frames'],labels['frames']):
            matched={ti:frame['accepted'][pi]['card_id'] for pi,ti in frame['accepted_localization']['matches']}
            for ti,c in enumerate(label['cards']):
                if c['card_id'] is not None:
                    uid=f'{label["source"]}:{label["frame"]}:target:{ti}'
                    outcomes[name][uid]={'expected':c['card_id'],'actual':matched.get(ti)}
    changes=[]
    for previous,current in zip(names,names[1:]):
        gained=[];lost=[]
        for uid,b in outcomes[current].items():
            a=outcomes[previous][uid]
            if a['actual']!=a['expected'] and b['actual']==b['expected']:gained.append(uid)
            if a['actual']==a['expected'] and b['actual']!=b['expected']:lost.append(uid)
        changes.append({'from':previous,'to':current,'correct_gained':gained,'correct_lost':lost})
    (output/'paired_changes.json').write_text(json.dumps(changes,indent=2))
    examples=[]
    for identity, source in [(37818794,'paris'),(58820923,'fourth'),(47222536,'theme-later')]:
        found=next((c for c in report['cases'] if c['kind']=='detected' and c['source']==source
                    and variants['classifier']['case_predictions'][c['id']]['card_id'] is None
                    and variants['full']['case_predictions'][c['id']]['card_id']==identity
                    and (output/c['path']).is_file()),None)
        if found: examples.append(found)
    if examples:
        fig,axes=plt.subplots(len(examples),2,figsize=(7,4*len(examples)),squeeze=False,layout='constrained')
        for pair,c in zip(axes,examples):
            image=plt.imread(output/c['path'])
            for ax,variant in zip(pair,['classifier','full']):
                pred=variants[variant]['case_predictions'][c['id']]
                name=pred['candidates'][0]['name'] if pred['card_id'] is not None else 'Unknown / rejected'
                ax.imshow(image);ax.axis('off')
                ax.set_title(('B0' if variant=='classifier' else 'B3')+': '+name+'\n'+c['source']+' frame '+str(c['frame']),fontsize=10)
        fig.savefig(output/'recovered_examples.png',dpi=150);plt.close(fig)
    # Counts rather than an accuracy-only bar avoid rewarding rejection of everything.
    x=np.arange(4);correct=np.array([r['correct'] for r in rows]);wrong=np.array([r['wrong'] for r in rows]);unknown=np.array([r['unknown_or_missed'] for r in rows])
    fig,ax=plt.subplots(figsize=(9,5),layout='constrained')
    ax.bar(x,correct,color='#287c62',label='Correct ID')
    ax.bar(x,wrong,bottom=correct,color='#bd4940',label='Wrong accepted ID')
    ax.bar(x,unknown,bottom=correct+wrong,color='#d1d5da',label='Unknown / missed')
    for i,r in enumerate(rows):ax.text(i,r['correct']/2,f"{r['correct']}/{r['known_targets']}",ha='center',va='center',color='white',fontweight='bold')
    ax.set(xticks=x,xticklabels=['B0\nClassifier','B1\n+ Artwork','B2\n+ Geometry','B3\n+ Consensus'],ylabel='Verified card appearances',title=f'Same {rows[0]["known_targets"]} verified appearances; no threshold retuning',ylim=(0,rows[0]['known_targets']+7))
    ax.legend(loc='upper center',ncol=3,frameon=False);ax.spines[['top','right']].set_visible(False)
    for suffix in ['png','svg']:save_figure(fig,output/f'identity_outcomes.{suffix}')
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4),layout='constrained');med=[r['median_ms_per_detected_crop'] for r in rows];p95=[r['p95_ms_per_detected_crop'] for r in rows]
    ax.bar(x,med,color='#286c95',label='Median');ax.scatter(x,p95,color='#ad4e20',label='95th percentile',zorder=3)
    ax.set(xticks=x,xticklabels=['B0','B1','B2','B3'],ylabel='Milliseconds per detected crop',title='Measured serial CPU recognition; excludes detector / GUI')
    ax.legend(frameon=False);ax.spines[['top','right']].set_visible(False)
    for suffix in ['png','svg']:save_figure(fig,output/f'latency.{suffix}')
    plt.close(fig)
    def pct(value):return 'N/A' if value is None else f'{value*100:.1f}%'
    lines=['# ผลเปรียบเทียบ baseline + 3 adjustments','',
           'รายงานนี้สร้างจากการรันจริงบน input pixels ชุดเดียวกันทั้งหมด ไม่ได้รวมตัวเลขจากคนละชุดทดสอบ และไม่ได้เลือก threshold ใหม่จากผลตารางนี้','',
           '| รุ่น | ส่วนที่ใช้ | ถูก / เฉลยทั้งหมด | รับชื่อผิด | unknown/พลาด | median ms/crop | p95 ms/crop |',
           '| --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for i,r in enumerate(rows):
        lines.append(f"| B{i} | {report['protocol']['variants'][r['variant']]} | {r['correct']}/{r['known_targets']} ({pct(r['correct_rate'])}) | {r['wrong']} | {r['unknown_or_missed']} | {r['median_ms_per_detected_crop']:.1f} | {r['p95_ms_per_detected_crop']:.1f} |")
    lines += ['', '![Correct / wrong / unknown](identity_outcomes.png)','![CPU latency](latency.png)','',
              '## สิ่งที่ควบคุมและหน่วยนับ','',
              f"ใช้ {report['dataset']['frames']} เฟรมจาก 4 recording (5 ช่วงคลิป), เฉลย ID {report['dataset']['known_identity_observations']} appearances จาก {report['dataset']['unique_known_identities']} IDs และ background {rows[0]['background_crops']} crops จำนวนนี้ไม่ใช่การ์ดคนละใบทั้งหมด เพราะมีเฟรมใกล้กันและการ์ดซ้ำ",'',
              f"ตรวจจับครั้งเดียวแล้ว freeze {report['dataset']['queries']['detected']} detector crops รวมบริเวณที่ถูก ignore และใช้ oracle crops {report['dataset']['queries']['oracle']} ภาพกับ background crops เดิมให้ทุกวิธี clean pixels ของแต่ละ query มี SHA-256 ตรวจการแก้ไขระหว่างรัน ไม่ให้ annotation ปนเข้า input",'',
              'YOLO OBB checkpoint, detector size 1920, confidence .25, area cap .15, catalog, reference gallery, classifier weights, ROI, warp และ thresholds ใช้ชุดเดิมทั้งหมด ความแม่นจากการหากรอบจึงเท่ากันทุกแถวและไม่ใช่ผลดีขึ้นจาก recognition adjustment', '',
              'B0 ใช้ classifier + score/margin gate; B1 เพิ่ม artwork layout search/fallback และ veto เมื่อหลักฐานภาพอ้างอิงขัดกันอย่างชัดเจน; B2 เพิ่ม ORB geometry; B3 เพิ่ม crop consensus ในตำแหน่งเดิมของ pipeline production (consensus ก่อน geometry fallback) จึงเป็นการเพิ่มองค์ประกอบสะสม ไม่ใช่การฝึกโมเดลใหม่ 4 ตัว', '',
              'B0 ใช้ conservative gate ที่สืบทอดจาก production (.5/.2) ไม่ได้ tune baseline แยกเพื่อหาค่าที่ดีที่สุด จึงสรุปได้เพียงผลของส่วนเพิ่มภายใต้ protocol นี้ ไม่ใช่ว่า hybrid เหนือกว่า classifier ที่ปรับ hyperparameters ดีที่สุดแล้ว', '',
              'ไม่แสดง accepted precision เพียงอย่างเดียว เพราะการปฏิเสธหลายภาพอาจทำให้ precision สูงโดย coverage ต่ำ ค่าในตารางคือ correct ID / เป้าหมายที่มีเฉลยทั้งหมด จึงนับ unknown เป็นกรณีที่ยังตอบถูกไม่ได้', '',
              '## แยกความแม่นออกจากขอบเขต vocabulary','',
              f"ID ที่ไม่มีใน classifier vocabulary คือ {report['dataset']['outside_classifier_vocabulary']} แต่มีใน reference gallery การเพิ่มส่วน classical จึงอาจเพิ่มทั้ง coverage และคุณภาพการตัดสินใจ ตารางต่อไปจำกัดเฉพาะ ID ที่ classifier รองรับร่วมกัน จึงไม่ให้ประโยชน์จาก coverage ที่เพิ่มมาปนกัน",'',
              '| รุ่น | ทุกเป้าหมาย | เฉพาะ classifier-supported IDs | macro recall ราย ID (ทุก ID) |', '| --- | ---: | ---: | ---: |']
    for i,r in enumerate(rows):lines.append(f"| B{i} | {r['correct']}/{r['known_targets']} | {r['common_support_correct']}/{r['common_support_total']} | {pct(r['identity_macro_recall'])} |")
    lines += ['', 'Macro recall เฉลี่ยอัตราตอบถูกของแต่ละ ID โดยให้น้ำหนักแต่ละ ID เท่ากัน จึงลดผลจากการ์ดที่ปรากฏซ้ำหลายเฟรม แต่ยังไม่แก้ปัญหา sample size เล็กหรือ domain overlap','',
              '## เปรียบเทียบแบบจับคู่ทีละ appearance','']
    for c in changes:lines.append(f"จาก {c['from']} → {c['to']}: เป้าหมายที่เปลี่ยนจากยังไม่ถูกเป็นถูก {len(c['correct_gained'])} ครั้ง และที่เคยถูกแล้วเสียไป {len(c['correct_lost'])} ครั้ง รายการเฟรมอยู่ใน paired_changes.json\n")
    if examples: lines += ['![Same crops: baseline rejection vs full recognition](recovered_examples.png)', '']
    lines += ['## Background, oracle และการแยกชุดข้อมูล','',
              '| รุ่น | Oracle crop ถูก/ทั้งหมด | Background false accepts | Development ถูก/ทั้งหมด | Temporal check ถูก/ทั้งหมด |', '| --- | ---: | ---: | ---: | ---: |']
    for i,r in enumerate(rows):
        v=variants[r['variant']];dev=v['splits'].get('development',{});temp=v['splits'].get('temporal_check',{})
        lines.append(f"| B{i} | {r['oracle_correct']}/{r['known_targets']} | {r['background_false_accepts']}/{r['background_crops']} | {dev.get('end_to_end_correct_id')}/{dev.get('known_targets')} | {temp.get('end_to_end_correct_id')}/{temp.get('known_targets')} |")
    lines += ['', f"มีเป้าหมาย ID ไม่ได้ยืนยัน {report['dataset']['identity_unverified_targets']} appearances ซึ่งถูกแยกออกจาก ID accuracy ไม่ถือว่า ID ที่ระบบตอบให้กลุ่มนี้ถูกโดยอัตโนมัติ Oracle crop ใช้ตำแหน่งเฉลย จึงเป็นการวัด recognition เมื่อไม่ต้องรับความผิดพลาดจากการหากรอบ ส่วนผลหลักใช้กรอบจาก detector",'',
              'Oracle ไม่ใช่ mathematical upper bound: polygon ที่คนวาดกับกรอบ detector ให้ crop boundary ต่างกัน จึงอาจช่วยหรือทำให้ classifier ข้าม threshold คนละแบบได้ เช่น B0 ได้ oracle ถูก 23/48 แต่กรอบ detector ถูก 26/48 ภายใต้ชุดนี้ ไม่ควรตีความว่า oracle ต้องได้คะแนนสูงกว่าเสมอ', '',
              'ข้อมูล development ถูกใช้พัฒนาระบบมาก่อนแล้ว ส่วน temporal check มีเพียง 2 เฟรมจากกล้องเดิมและอยู่ใกล้ช่วงพัฒนา มี annotation audit ที่บันทึกการแก้เฉลยไว้ จึงไม่ใช่ blind/cross-camera test การเทียบนี้อธิบายผลภายในชุดข้อมูลเดิม ไม่ใช่หลักฐาน generalization และไม่ใช้เลือก threshold รอบใหม่','',
              '## วิธีจับเวลาและความสามารถทำซ้ำ','',
              f"รัน recognition ทุก query ซ้ำ {report['protocol']['repeats']} รอบ โดยเปลี่ยนลำดับ variants แบบหมุนและสุ่มลำดับ query ด้วย seed เดียวกันในแต่ละรอบ ใช้ session เดียวกัน มี warmup ก่อนจับเวลา แต่ไม่มีการ cache prediction เพื่อหลบ computation ตัวเลข accuracy ใช้ผลรอบแรกเท่านั้น ไม่เพิ่มจำนวนตัวอย่างเพราะรันซ้ำ",'',
              f"พบผลทำนายที่ต่างระหว่างรอบ {len(report['repeat_prediction_disagreements'])} รายการ รายละเอียดอยู่ใน report.json Timing ใช้ CPU แบบ serial, PyTorch {report['runtime']['torch_threads']} threads, ONNX {report['runtime']['onnx_threads']} threads ไม่รวม decode/render/GUI และไม่แปลงเป็นคำอ้าง FPS ของแอป",'',
              'เวลา median/p95 อาจขึ้นกับอุณหภูมิและงานอื่นของเครื่อง การหมุน 3 รอบไม่ได้ทำให้ทุก variant อยู่ทุกลำดับครบทั้ง 4 ตำแหน่ง จึงใช้เป็นการวัดภายในเครื่องครั้งนี้ ไม่ใช่ benchmark ฮาร์ดแวร์อย่างเป็นทางการ ไม่มีการคำนวณช่วงความเชื่อมั่นแบบถือว่าเฟรมทั้งหมดเป็นตัวอย่างอิสระ','',
              'คำสั่งรันและข้อจำกัดเพิ่มเติมอยู่ใน README ของโฟลเดอร์ experiment ส่วน report.json มี hashes ของคลิป โมเดล catalog index labels และ implementation เพื่อเทียบ input ให้ตรงกัน CSV เก็บทั้งผลสรุปและคำทำนายทีละ query', '',
              '## ข้อสรุปที่ใช้พูดได้','',
              f"บนชุดนี้ B0 ตอบถูก {rows[0]['correct']}/{rows[0]['known_targets']} และ B3 ตอบถูก {rows[-1]['correct']}/{rows[-1]['known_targets']} โดย B3 มี wrong accepted ID {rows[-1]['wrong']} และ unknown/พลาด {rows[-1]['unknown_or_missed']} การเลือกใช้งานต้องดู latency ที่เพิ่มขึ้นด้วย ไม่ใช่ดูเฉพาะจำนวนตอบถูก",'',
              'ยังสรุปไม่ได้ว่าแต่ละโมดูลช่วยกับทุกกล้องหรือทุกการ์ด ไม่ได้วัด mAP จากตารางนี้ ไม่ได้วัด banlist accuracy ด้วยเฉลยอิสระ และ background rejection ไม่ใช่การประเมิน unknown card identities อย่างครบถ้วน ก่อนใช้งานกับกล้องจริงควรเก็บชุดที่มีคนอื่นตรวจเฉลยและไม่เคยใช้ปรับระบบเพิ่ม']
    (output/'comparison_th.md').write_text('\n'.join(lines)+'\n')
    (output/'summary.json').write_text(json.dumps({'rows':rows,'paired_changes':changes,'dataset':report['dataset'],'detector_latency':report['detector_latency'],'repeat_prediction_disagreements':report['repeat_prediction_disagreements']},indent=2))
    return rows

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--report',type=Path,required=True);p.add_argument('--labels',type=Path,default=Path('validation/demo_validation_labels.json'));p.add_argument('--output-dir',type=Path,required=True)
    a=p.parse_args();export(json.loads(a.report.read_text()),json.loads(a.labels.read_text()),a.output_dir)

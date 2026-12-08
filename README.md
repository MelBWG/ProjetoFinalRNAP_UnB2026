# ProjetoFinalRNAP_UnB2026
Repositório para o código do projeto final da disciplina

Para permitir reprodutibilidade dos experimentos, os arquivos foram separados da seguinte forma:
- treino_professores.py - Treinamento dos transformers uni-modais para destilação
- treino_destilacao.py - Processo de destilacao do modelo aluno
- video_conversion_mmfi.py - Codigo para converter vídeos de depth map em .npy do MMFi
- video_conversion_pku.py - Codigo para converter vídeos de depth map em .npy do PKU-MMD

### Atenção:
- Nesse repositório não incluí diretamente códigos de repositórios externos nem dados desses datasets porque são muito
grandes. Fica sob responsabilidade do usuário.

### Correção do DataLoader do MMFi para carregar arquivos .npy
O dataset PKU alterado está no arquivo dos professores. Para o caso do MMFi é necessário mudar 
a função read_dir do arquivo mmfi.py (a partir da linha 212):

De:

`elif mod == 'depth':`
            `for img in sorted(glob.glob(os.path.join(dir, "frame*.png"))):`
                `_cv_img = cv2.imread(img, cv2.IMREAD_UNCHANGED)  # Default depth value is 16-bit`
                `_cv_img *= 0.001  # Convert unit to meter`
                `data.append(_cv_img)`
            `data = np.array(data)`


Para:

`elif mod == 'depth':`
            `seq_dir = os.path.dirname(dir)`
            `hits = glob.glob(os.path.join(seq_dir, "*_depth60.npy"))   # match your NUM_FRAMES`
            `if len(hits) != 1:`
                `return None`     
            `data = np.load(hits[0]).astype(np.float32) * 0.001`
            `data = np.array(data)`


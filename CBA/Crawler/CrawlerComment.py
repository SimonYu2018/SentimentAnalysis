import csv
import json

import requests


courseCommentUrl = "https://www.icourse163.org/web/j/mocCourseV2RpcBean.getCourseEvaluatePaginationByCourseIdOrTermId.rpc?csrfKey=275b00ee3c7a44b682bee2f8052485ce"
# 请求头
headers = {
    "authority": "www.icourse163.org",
    "Accept": "*/*",
    "Accept-Encoding": "gzip, deflate, br",
    "Accept-Language": "zh-CN,zh;q=0.9",
    "Cache-Control": "no-cache",
    "Content-Type": "application/x-www-form-urlencoded;charset=UTF-8",
    #cookie 需要实时更新
    "Cookie": "EDUWEBDEVICE=15f25eabe05e4c3691329012ed8f4140; WM_TID=HhXjeAnVKF9EFAQVFBODcgRK4%2Fr5owNh; __yadk_uid=QHAhytHaYzmL3b95vU3vbqTnD6YpeW1P; MOOC_PRIVACY_INFO_APPROVED=true; hasVolume=true; videoVolume=1; videoRate=1; NTESSTUDYSI=275b00ee3c7a44b682bee2f8052485ce; hb_MA-A976-948FFA05E931_source=ntp.msn.cn; Hm_lvt_77dc9a9d49448cf5e629e5bebaa5500b=1742784132,1742867317,1742952318,1743251300; HMACCOUNT=D42D6D3665947AE7; WM_NI=wRy9FP9dFFiHZv4QufXjiB4ieFpL41a%2Fc7AkZJ3tcpP%2Fv9MHJtL4SFQ6ghNNjeZNWMEMdtnDOuNXTFrYSSv3RccEV5cYkDq6gmEl%2BI%2Bey%2FOk%2B86OP6s4xp9OQmU70OIYMUU%3D; WM_NIKE=9ca17ae2e6ffcda170e2e6ee82b85eb79f88b2cd41b5868fb6d84f829b8eb0db52b3b998d8d45a8c8f869bd42af0fea7c3b92ab58eb7dac55cfbbc8aa7ec449aaafcb2f86e9cb6a7a3b763a79ac0adb73ba3f1add8c4619a96fd95e27c94f1badad0448aac84d5d24e93eaa989cd46aabb96afd6478793ac95ed508dab82b9d74eb2879db4f53992bdada6d53fa187a5a5f43ea5b38b8daa43e9bbb7d0ce61e9e8fab0d33eb1ecb891bc4593b39bd8b3458b8783b6d837e2a3; Hm_lpvt_77dc9a9d49448cf5e629e5bebaa5500b=1743253796",
    "Edu-Script-Token": "86e15cb94fc64669b48e60cff60e92c6",
    "Origin": "https://www.icourse163.org",
    "Pragma": "no-cache",
    "Referer": "https://www.icourse163.org/channel",
    "Sec-Ch-Ua": '"Chromium";v="134", "Not:A-Brand";v="24", "Microsoft Edge";v="134"',
    "Sec-Ch-Ua-Mobile": "?0",
    "Sec-Ch-Ua-Platform": "Windows",
    "Sec-Fetch-Dest": "empty",
    "Sec-Fetch-Mode": "cors",
    "Sec-Fetch-Site": "same-origin",
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/134.0.0.0 Safari/537.36"
}
input_path = 'excellent_course_data.csv'
output_path_path = '../DataClean/comment_data.csv'
with open(input_path, 'r',newline='', encoding='utf-8-sig') as csvfile1,\
     open(output_path_path, 'w', newline='', encoding='utf-8') as csvfile2:
    #读文件
    reader = csv.reader(csvfile1)
    next(reader)
    # 写文件表头
    fields = ['id', 'commentorId','userNickName', 'comment','mark','courseId']
    #写文件
    writer = csv.writer(csvfile2)
    # 写入表头
    writer.writerow(fields)
    commentNum = 0
    for rrow in reader:
        print(rrow)
        # 设置请求参数
        courseId =rrow[0]
        commentPageIndex = 1
        while True:
            data = {
                'courseId': str(courseId),
                'pageIndex': str(commentPageIndex),
                'pageSize': str(20),
                'orderBy': str(3)
            }
            try:
                # 发送请求
                response = requests.post(courseCommentUrl, data=data, headers=headers)
                response.raise_for_status()
            except requests.exceptions.RequestException as e:
                print(f"请求失败: {e}")
                exit()
            # 当前页数+1，完成下次翻页操作
            commentPageIndex += 1
            # 接收所有类别的数据
            parsed_data = json.loads(response.text)
            # 将数据转为utf-8模式
            for key, value in parsed_data.items():
                if isinstance(value, str):
                    parsed_data[key] = value.encode('utf-8').decode('unicode-escape')
            for comment in parsed_data['result']['list']:
                #根据数据发现取出来的值为空，这里先过滤掉
                if comment:
                    prow = [comment[field] for field in fields]
                    prow[-1] = rrow[0]
                    writer.writerow(prow)
                    print(prow)
                    commentNum += 1
            if commentPageIndex > parsed_data["result"]["query"]["totlePageCount"]:
                break
    print(f'一共扫描了{commentNum}条评论')
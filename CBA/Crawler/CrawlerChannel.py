# 定义获取课程类别的url
import csv
import json
from re import split

import requests

baseurl = "https://www.icourse163.org/web/j/indexBeanV3.getCategoryInfo.rpc?csrfKey=86e15cb94fc64669b48e60cff60e92c6"
# 请求头
headers = {
    "authority": "www.icourse163.org",
    "Accept": "*/*",
    "Accept-Encoding": "gzip, deflate, br",
    "Accept-Language": "zh-CN,zh;q=0.9",
    "Cache-Control": "no-cache",
    "Content-Length": "0",
    "Content-Type": "application/x-www-form-urlencoded;charset=UTF-8",
    "Cookie": "EDUWEBDEVICE=15f25eabe05e4c3691329012ed8f4140; WM_TID=HhXjeAnVKF9EFAQVFBODcgRK4%2Fr5owNh; __yadk_uid=QHAhytHaYzmL3b95vU3vbqTnD6YpeW1P; MOOC_PRIVACY_INFO_APPROVED=true; hasVolume=true; videoVolume=1; videoRate=1; Hm_lvt_77dc9a9d49448cf5e629e5bebaa5500b=1742720671,1742784132,1742867317,1742952318; HMACCOUNT=D42D6D3665947AE7; NTESSTUDYSI=86e15cb94fc64669b48e60cff60e92c6; hb_MA-A976-948FFA05E931_source=cn.bing.com; WM_NI=Yg4w2oQJ25xfEZHZh1RQS4uaVWwilGcbd8kZdIRXp9JwC0Zg8AYAIdk1br5BBYtRvI35Aw8Rl1U8yXMrR1KbD8qIFLwgeqUbRNv8ITDm3ZJy8HThumvBL2wSMsepZkIaVUs%3D; WM_NIKE=9ca17ae2e6ffcda170e2e6eea2fb47b58ff98ad84ab3eb8ea3c44a829b8facdb53b6bbacbbf35eb88cff99c82af0fea7c3b92a9bb9fc98b1659396fed6fb6e878688bbeb3b928f9dd5f86b9689b98aef4da1beacd9ea52a8979eb9f3338aa98dd1d96dfc9f97a2cc70a9efae93b84a8287bcb3f543f1eb8f98bb5ab0ef9bd9fc548fae9ed2ca6a88e8bfaac548b5b9ab92d86a9292bad9cc6088b3fdbbc973fc989c89f867b69e84d3f6598fadab91d9618bbf9ab6f237e2a3; Hm_lpvt_77dc9a9d49448cf5e629e5bebaa5500b=1743150728",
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
try:
    # 发送请求
    response = requests.post(baseurl, headers=headers, timeout=10)
    response.raise_for_status()
except requests.exceptions.RequestException as e:
    print(f"请求失败: {e}")
    exit()
# 接收所有类别的数据
parsed_data = json.loads(response.text)
print(parsed_data)
# 将数据转为utf-8模式
for key, value in parsed_data.items():
    if isinstance(value, str):
        parsed_data[key] = value.encode('utf-8').decode('unicode-escape')
#表头
fields = ['id', 'channelName', 'targetUrl', 'picUrl', 'weight', 'childCategoryName']
with open('channel_data.csv', 'w', newline='', encoding='utf-8-sig') as csvfile:
    writer = csv.writer(csvfile)
    writer.writerow(fields)
    # 按照json数据 遍历写入数据即可
    for channel in parsed_data['result']:
        row = [channel[field] for field in fields[1:5]]
        if channel['courseCategoryDtos']!=None:
            #courseCategoryDtos存放的是类别的子类别
            childName = []
            for childChannle in channel['courseCategoryDtos']:
                childName.append(childChannle['name'])
            names =','.join(childName)
            #将子类别名称填入csv中
            row.append(names)
        else:
            row.append('')
        #从url链接中获取类别id
        id = channel['targetUrl'].split( '/')[-1].split('.')[0]
        row.insert(0,id)
        writer.writerow(row)

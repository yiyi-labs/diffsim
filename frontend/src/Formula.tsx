import katex from 'katex';
export function Formula({tex}:{tex:string}){
 return <div className="formula math-formula" dangerouslySetInnerHTML={{__html:katex.renderToString(tex,{displayMode:true,throwOnError:false,trust:false})}}/>;
}
